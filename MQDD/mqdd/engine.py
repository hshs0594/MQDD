"""Training and cached, one-step forecast evaluation."""

import math
import random
import torch
import numpy as np
from .model import HierarchicalMultiViewTransformer


def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class Mean(torch.nn.Module):
    def __init__(self, u):
        super().__init__()
        self.u = u

    def forward(self, z):
        return z.reshape(len(z), self.u, -1).mean(1)


def build(c, device):
    net = HierarchicalMultiViewTransformer(c, device)
    if c["readout"] == "mean":
        net.time_encoder_decoder.time_view_proj = Mean(c["num_time_views"])
    return net.to(device)


def fit(c, tr, *, bf16=False):
    s = c["seed"]
    seed(s)
    net = build(c, tr.device)
    net.optimizer = torch.optim.AdamW(
        net.parameters(), lr=c["lr"], weight_decay=1e-5, fused=tr.is_cuda
    )
    net.scheduler = torch.optim.lr_scheduler.StepLR(net.optimizer, 5, 0.9)
    net.train()
    ids = torch.arange(0, len(tr), c["stride"], device=tr.device)
    pad = torch.arange(1 - c["window_size"], 0, device=tr.device)
    losses = []
    gen = torch.Generator(device=tr.device).manual_seed(s + 31)
    noisegen = torch.Generator(device=tr.device).manual_seed(s + 47)
    torch.manual_seed(s + 457)
    for epoch in range(c["nb_epoch"]):
        total = 0
        for idx in ids[torch.randperm(len(ids), generator=gen, device=tr.device)].split(
            c["batch_size"]
        ):
            v = tr[(idx[:, None] + pad).clamp_min(0)]
            mask = (
                torch.rand(v.shape, generator=noisegen, device=v.device)
                < c["noise_ratio"]
            )
            sigma = v.std(dim=(0, 1), keepdim=True) + 1e-4
            x = v + mask * (
                torch.randn(v.shape, generator=noisegen, device=v.device) * sigma * 0.5
            )
            net.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(tr.device.type, dtype=torch.bfloat16, enabled=bf16):
                pred, zi, zb, g, rec = net(x)
            # Only the history is perturbed. The next observation stays unchanged.
            predloss = (pred.float() - tr[idx]).square().mean()
            obj = predloss + net.get_ortho_loss()
            bce = torch.nn.functional.binary_cross_entropy(
                g.float().mean(2), mask.any(-1, keepdim=True).float()
            )
            obj = (
                obj
                + c["local_rec_weight"] * (rec.float() - x).square().mean()
                + c["gate_weight"] * bce
                + net.get_disentanglement_loss(zi.float(), zb.float(), g.float())
            )
            obj.backward()
            net.optimizer.step()
            total = total + predloss.detach() * len(idx)
        net.scheduler.step()
        losses.append(float(total / len(ids)))
    if not math.isfinite(losses[-1]):
        raise FloatingPointError("Non-finite training loss")
    return net.eval(), losses


@torch.inference_mode()
def errors(net, x, batch_size=None):
    """Compute per-channel squared errors in time order using cached sensor features."""
    net.eval()
    batch_size = batch_size or (1024 if x.is_cuda else 128)
    length = net.window_size - 1
    h = torch.cat(
        [
            net.sensor_encoder(v.unsqueeze(0))[0][0]
            for v in x.split(2048 if x.is_cuda else 512)
        ]
    )
    offsets = torch.arange(-length, 0, device=x.device)
    batches = []
    for rows in torch.arange(len(x), device=x.device).split(batch_size):
        indices = (rows[:, None] + offsets).clamp_min(0)
        prediction = net.time_encoder_decoder(h[indices])[0]
        batches.append((prediction - x[rows]).square())
    return torch.cat(batches)
