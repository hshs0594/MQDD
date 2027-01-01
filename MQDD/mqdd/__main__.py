"""Train and evaluate MQDD for one benchmark dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load, scale
from .engine import build, errors, fit
from .metrics import metrics

SETTINGS = json.loads(
    Path(__file__).with_name("settings.json").read_text(encoding="utf-8")
)
METRICS = ("point_F1", "PA_F1", "AP")


def run(args):
    config = SETTINGS[args.dataset].copy()
    if args.seed is not None:
        config["seed"] = args.seed
    entries = list(load(args.data).items())
    stop = args.first + args.count if args.count else None
    entries = entries[args.first : stop]
    if not entries:
        raise ValueError("Empty entity selection.")
    if args.weights and len(entries) != 1:
        raise ValueError(
            "Select a single entity with --first and --count 1 when loading weights."
        )
    folder = args.output / args.dataset
    folder.mkdir(exist_ok=False, parents=True)
    if args.dataset == "WADI":
        print("The reference WADI file reports agreement with a sensor field.")
    results = []
    for index, (entity, entry) in enumerate(entries, start=args.first):
        print(f"{args.dataset} entity {entity} on {args.device}", flush=True)
        train, x, y = scale(
            entry, args.device, config["n_feats"], wadi=args.dataset == "WADI"
        )
        if args.weights:
            model = build(config, args.device)
            state = torch.load(args.weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state.get("model_state_dict", state))
            losses = []
        else:
            model, losses = fit(config, train, bf16=args.bf16)
        score = errors(model, x).mean(-1).cpu().numpy()
        values = metrics(y, score)
        results.append(values)
        report = dict(zip(METRICS, values))
        dest = folder / f"{index:03d}"
        dest.mkdir()
        if args.save_model:
            torch.save(model.state_dict(), dest / "weights.pt")
        np.savez_compressed(dest / "scores.npz", forecast=score)
        record = dict(entity=str(entity), metrics=report, train_mse=losses)
        (dest / "run.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(report), flush=True)
        del model
    summary = dict(
        dataset=args.dataset,
        config=config,
        entities=len(results),
        first=args.first,
        device=args.device,
        bf16=args.bf16,
        loaded_weights=bool(args.weights),
        mean=dict(zip(METRICS, np.asarray(results).mean(axis=0).tolist())),
    )
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Entity mean", json.dumps(summary["mean"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(SETTINGS))
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Trusted benchmark .pkl or one numeric .npz",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--bf16", action="store_true", help="Use BF16 for training on supported GPUs"
    )
    parser.add_argument(
        "--first", type=int, default=0, help="First zero-based entity index"
    )
    parser.add_argument(
        "--count", type=int, help="Number of entities, defaults to all remaining"
    )
    parser.add_argument(
        "--seed", type=int, help="Training seed, defaults to the dataset setting"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--save-model", action="store_true", help="Save final weights per entity"
    )
    group.add_argument(
        "--weights", type=Path, help="Evaluate a single trained model without training"
    )
    args = parser.parse_args()
    if args.first < 0 or (args.count is not None and args.count < 1):
        parser.error("Invalid entity range.")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("Invalid seed.")
    if args.weights and (args.seed is not None or args.bf16):
        parser.error("Training options cannot be used with --weights.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable.")
    if args.bf16 and (args.device != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 requires a compatible GPU.")
    torch.set_num_threads(3)
    try:
        run(args)
    except FileExistsError as exc:
        parser.error(f"{exc.filename} already exists. Choose another --output.")
    except (ValueError, KeyError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
