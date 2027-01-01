import torch
from torch import nn
import torch.nn.functional as F


class PeriodicContinuousEncoder(nn.Module):
    """Learn separate sinusoidal frequency and phase parameters for each channel."""

    def __init__(self, num_features, d_model, sigma=1.0):
        super().__init__()
        self.d_model = d_model
        assert d_model % 2 == 0, "d_model must be even for sin/cos split"
        self.freq_weights = nn.Parameter(
            torch.randn(num_features, d_model // 2) * sigma
        )
        self.phase_biases = nn.Parameter(torch.zeros(num_features, d_model // 2))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )

    def forward(self, x, feature_ids):
        w = torch.nn.functional.embedding(feature_ids, self.freq_weights)
        b = torch.nn.functional.embedding(feature_ids, self.phase_biases)
        proj = x.unsqueeze(-1) * w + b
        emb = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.mlp(emb)


class MultiViewMemoryEmbedding(nn.Module):
    """Generate query tokens as softmax-weighted combinations of a shared memory."""

    def __init__(self, num_views, num_memories=16, d_model=64, memory="tied"):
        super().__init__()
        self.num_views = num_views
        self.d_model = d_model
        self.num_memories = num_memories
        self.memory_base = nn.Parameter(torch.randn(num_memories, d_model))
        self.memory = memory
        if memory == "projected":
            self.proj_key = nn.Linear(d_model, d_model, bias=False)
            self.proj_value = nn.Linear(d_model, d_model, bias=False)
        else:
            self.temperature = nn.Parameter(torch.ones(1) * 0.1)
        self.view_queries = nn.Parameter(torch.randn(num_views, d_model))
        nn.init.xavier_uniform_(self.memory_base)
        nn.init.xavier_uniform_(self.view_queries)

    def forward(self, batch_size):
        Q_views = self.view_queries.unsqueeze(0).expand(batch_size, -1, -1)
        if self.memory == "projected":
            keys = self.proj_key(self.memory_base)
            values = self.proj_value(self.memory_base)
            attn_scores = (Q_views @ keys.T) * self.d_model**-0.5
        else:
            values = self.memory_base
            attn_scores = (Q_views @ self.memory_base.T) / self.temperature.clamp_min(
                0.01
            )
        attn_weights = F.softmax(attn_scores, dim=-1)
        return attn_weights @ values, attn_weights

    def get_orthogonality_loss(self, weight=1.0):
        M_norm = F.normalize(self.memory_base, p=2, dim=1)
        gram_mem = torch.mm(M_norm, M_norm.t())
        identity_mem = torch.eye(self.num_memories, device=self.memory_base.device)
        loss_mem = ((gram_mem - identity_mem) ** 2).sum()
        if self.memory == "projected":
            return weight * loss_mem
        Q_norm = F.normalize(self.view_queries, p=2, dim=1)
        gram_q = torch.mm(Q_norm, Q_norm.t())
        identity_q = torch.eye(self.num_views, device=self.view_queries.device)
        loss_q = ((gram_q - identity_q) ** 2).sum()
        return weight * (loss_mem + loss_q)


class SensorLevelEncoder(nn.Module):
    """Summarize each time step with masked sensor queries."""

    def __init__(
        self,
        num_sensors,
        d_model,
        num_views=4,
        num_memories=16,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
        sigma=1.0,
        disentangle_weight=0.1,
        sparsity_weight=0.01,
        memory="tied",
    ):
        super().__init__()
        self.num_sensors = num_sensors
        self.d_model = d_model
        self.num_views = num_views
        self.disentangle_weight = disentangle_weight
        self.sparsity_weight = sparsity_weight
        self.periodic_encoder = PeriodicContinuousEncoder(
            num_features=num_sensors, d_model=d_model, sigma=sigma
        )
        self.sensor_embeddings = nn.Parameter(torch.randn(num_sensors, d_model) * 0.02)
        self.view_agg_generator = MultiViewMemoryEmbedding(
            num_views=num_views,
            num_memories=num_memories,
            d_model=d_model,
            memory=memory,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.disentanglement_module = ViewWiseDisentanglement(
            embed_dim=d_model,
            num_views=num_views,
            disentangle_weight=disentangle_weight,
            sparsity_weight=sparsity_weight,
        )
        self.local_reconstructor = nn.Linear(d_model, num_sensors)
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, sensor_ids=None):
        """Encode batches of histories, each with shape (time, sensors)."""
        if x.ndim != 3 or x.size(2) != self.num_sensors:
            raise ValueError(f"Expected [batch, time, {self.num_sensors}]")
        return self._forward_batch_steps(x, sensor_ids)

    def _forward_batch_steps(self, x, sensor_ids=None):
        batch_size, T, num_sensors = x.shape
        x_flat = x.reshape(batch_size * T, num_sensors)
        if sensor_ids is None:
            sensor_ids_flat = (
                torch.arange(num_sensors, device=x.device)
                .unsqueeze(0)
                .expand(batch_size * T, -1)
            )
        else:
            sensor_ids_flat = sensor_ids.reshape(batch_size * T, num_sensors)
        periodic_emb = self.periodic_encoder(x_flat, sensor_ids_flat)
        sensor_emb = periodic_emb + self.sensor_embeddings.unsqueeze(0)
        view_tokens, _ = self.view_agg_generator(batch_size * T)
        combined_emb = torch.cat([sensor_emb, view_tokens], dim=1)
        seq_len = self.num_sensors + self.num_views
        # Queries see all inputs and themselves. Inputs cannot read queries.
        attn_mask = torch.zeros(
            (seq_len, seq_len), dtype=torch.bool, device=combined_emb.device
        )
        attn_mask[: self.num_sensors, self.num_sensors :] = True
        attn_mask[self.num_sensors :, self.num_sensors :] = True
        for i in range(self.num_views):
            attn_mask[self.num_sensors + i, self.num_sensors + i] = False
        out = self.transformer(combined_emb, mask=attn_mask)
        time_step_views = out[:, -self.num_views :, :]
        z_invariant, z_bias, gate, z_fused = self.disentanglement_module(
            time_step_views
        )
        fused_mean = torch.mean(z_fused, dim=1)
        local_rec = self.local_reconstructor(fused_mean)
        local_rec = local_rec.reshape(batch_size, T, self.num_sensors)
        clean_features = z_invariant
        clean_features = clean_features.reshape(
            batch_size, T, self.num_views, self.d_model
        )
        assert z_invariant is not None and z_bias is not None and (gate is not None)
        z_invariant = z_invariant.reshape(batch_size, T, self.num_views, self.d_model)
        z_bias = z_bias.reshape(batch_size, T, self.num_views, self.d_model)
        gate = gate.reshape(batch_size, T, self.num_views, 1)
        return (self.norm(clean_features), z_invariant, z_bias, gate, local_rec)

    def get_ortho_loss(self, weight=0.01):
        return self.view_agg_generator.get_orthogonality_loss(weight)

    def get_disentanglement_loss(self, z_invariant, z_bias, gate):
        return self.disentanglement_module.get_loss(z_invariant, z_bias, gate)


class ViewWiseDisentanglement(nn.Module):
    """Project each view into a forecast feature and a gated reconstruction bypass."""

    def __init__(
        self, embed_dim, num_views=4, disentangle_weight=0.1, sparsity_weight=0.01
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_views = num_views
        self.disentangle_weight = disentangle_weight
        self.sparsity_weight = sparsity_weight
        self.invariant_projector = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim),
                    nn.LayerNorm(embed_dim),
                    nn.GELU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                for _ in range(num_views)
            ]
        )
        self.bias_projector = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim),
                    nn.LayerNorm(embed_dim),
                    nn.GELU(),
                    nn.Linear(embed_dim, embed_dim),
                )
                for _ in range(num_views)
            ]
        )
        # Retain the original state dictionary layout for loading trained checkpoints.
        self.register_buffer("view_gates", torch.full((num_views,), 0.5))
        self.adaptive_gate_net = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim // 4),
                    nn.ReLU(),
                    nn.Linear(embed_dim // 4, 1),
                    nn.Sigmoid(),
                )
                for _ in range(num_views)
            ]
        )
        self._init_parameters()

    def _init_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, view_embeddings):
        B_steps, V, D = view_embeddings.shape
        z_invariant_list = []
        z_bias_list = []
        gate_list = []
        for v in range(self.num_views):
            view_emb = view_embeddings[:, v, :]
            z_inv = self.invariant_projector[v](view_emb)
            z_bia = self.bias_projector[v](view_emb)
            gate_v = self.adaptive_gate_net[v](view_emb)
            z_invariant_list.append(z_inv)
            z_bias_list.append(z_bia)
            gate_list.append(gate_v)
        z_invariant = torch.stack(z_invariant_list, dim=1)
        z_bias = torch.stack(z_bias_list, dim=1)
        gate = torch.stack(gate_list, dim=1)
        z_fused = z_invariant + gate * z_bias
        return (z_invariant, z_bias, gate, z_fused)

    def get_loss(self, z_invariant, z_bias, gate):
        loss = torch.tensor(0.0, device=z_invariant.device, dtype=z_invariant.dtype)
        z_inv_norm = F.normalize(z_invariant, p=2, dim=-1)
        z_bias_norm = F.normalize(z_bias, p=2, dim=-1)
        cos_sim = torch.sum(z_inv_norm * z_bias_norm, dim=-1)
        ortho_loss = torch.mean(cos_sim**2)
        loss = loss + float(self.disentangle_weight) * ortho_loss
        sparsity_loss = torch.mean(torch.abs(gate))
        loss += self.sparsity_weight * sparsity_loss
        return loss


class TimeLevelEncoderDecoder(nn.Module):
    """Attend to the historical summaries and predict the next observation."""

    def __init__(
        self,
        d_model,
        num_sensors,
        num_sensor_views=4,
        num_time_views=4,
        num_memories=16,
        n_heads=4,
        n_layers=3,
        dropout=0.1,
        max_len=500,
        memory="tied",
        window_size=100,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_sensors = num_sensors
        self.num_time_views = num_time_views
        self.num_sensor_views = num_sensor_views
        self.norm = nn.LayerNorm(d_model)
        self.decoder_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_sensors),
        )
        self.time_view_proj = nn.Linear(d_model * num_time_views, d_model)
        self.time_pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.sensor_view_proj = nn.Linear(d_model * num_sensor_views, d_model)
        self.time_view_generator = MultiViewMemoryEmbedding(
            num_views=num_time_views,
            num_memories=num_memories,
            d_model=d_model,
            memory=memory,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encoder(self, sequence_views):
        batch_size, T, V_sensor, D = sequence_views.shape
        sequence_flat = sequence_views.reshape(batch_size, T, -1)
        sequence_proj = self.sensor_view_proj(sequence_flat)
        sequence_proj = sequence_proj + self.time_pos_emb[:, :T, :]
        time_view_tokens, _ = self.time_view_generator(batch_size)
        combined = torch.cat([sequence_proj, time_view_tokens], dim=1)
        seq_len = T + self.num_time_views
        # Queries see all inputs and themselves. Inputs cannot read queries.
        attn_mask = torch.zeros(
            (seq_len, seq_len), dtype=torch.bool, device=combined.device
        )
        attn_mask[:T, T:] = True
        attn_mask[T:, T:] = True
        for i in range(self.num_time_views):
            attn_mask[T + i, T + i] = False
        out = self.transformer(combined, mask=attn_mask)
        final_views = out[:, -self.num_time_views :, :]
        sequence_flat = final_views.reshape(batch_size, -1)
        averaged_view = self.time_view_proj(sequence_flat)
        return (self.norm(averaged_view), None)

    def decoder(self, aggregated_view):
        reconstructed_x = self.decoder_proj(aggregated_view)
        return reconstructed_x

    def forward(self, sequence_views):
        final_views, time_embeddings = self.encoder(sequence_views)
        predicted_next = self.decoder(final_views)
        return (predicted_next, time_embeddings)

    def get_ortho_loss(self, weight=0.01):
        return self.time_view_generator.get_orthogonality_loss(weight)


class HierarchicalMultiViewTransformer(nn.Module):
    """MQDD. Return forecast, predictive features, bypass features, gates and local reconstruction."""

    def __init__(self, args, device):
        super(HierarchicalMultiViewTransformer, self).__init__()
        self.args = args
        self.n_feats = args["n_feats"]
        self.window_size = args["window_size"]
        self.d_model = args["d_model"]
        self.lr = args["lr"]
        self.device = device
        self.num_sensor_views = args.get("num_sensor_views", 5)
        self.num_time_views = args.get("num_time_views", 5)
        self.num_memories = args.get("num_memories", 32)
        self.ortho_weight = args.get("ortho_weight", 0.01)
        self.disentangle_weight = args.get("disentangle_weight", 0.04)
        self.sparsity_weight = args.get("sparsity_weight", 0.01)
        self.sensor_encoder = SensorLevelEncoder(
            num_sensors=self.n_feats,
            d_model=self.d_model,
            num_views=self.num_sensor_views,
            num_memories=self.num_memories,
            n_heads=args.get("n_heads", 4),
            n_layers=args.get("sensor_layers", 2),
            dropout=args.get("dropout", 0.1),
            disentangle_weight=self.disentangle_weight,
            sparsity_weight=self.sparsity_weight,
            memory=args["memory"],
        )
        self.time_encoder_decoder = TimeLevelEncoderDecoder(
            d_model=self.d_model,
            num_sensors=self.n_feats,
            num_sensor_views=self.num_sensor_views,
            num_time_views=self.num_time_views,
            num_memories=self.num_memories,
            n_heads=args.get("n_heads", 4),
            n_layers=args.get("time_layers", 3),
            dropout=args.get("dropout", 0.1),
            max_len=self.window_size,
            window_size=self.window_size,
            memory=args["memory"],
        )

    def forward(self, x):
        batch_size, T, S = x.shape
        step_views, z_invariant, z_bias, gate, local_rec = self.sensor_encoder(
            x, sensor_ids=None
        )
        predicted_next, time_embeddings = self.time_encoder_decoder(step_views)
        return (predicted_next, z_invariant, z_bias, gate, local_rec)

    def get_disentanglement_loss(self, z_invariant, z_bias, gate):
        return self.sensor_encoder.get_disentanglement_loss(z_invariant, z_bias, gate)

    def get_ortho_loss(self):
        loss = 0
        loss += self.sensor_encoder.get_ortho_loss(self.ortho_weight)
        loss += self.time_encoder_decoder.get_ortho_loss(self.ortho_weight)
        return loss
