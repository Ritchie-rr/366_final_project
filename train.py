"""Train the 240-word model and evaluate it on ASL Citizen's held-out test signers.

    python train.py --run-name step1_hand_aug_attn_s44 --features hand --strong-augment --pooling attention --wandb

Saves best.pt, labels.json, history.csv, per_word.csv and results.json to
<data-root>/runs/<run-name>. The test set is only used once, after training.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
for folder in ("data_src", "model_src"):
    sys.path.insert(0, os.path.join(ROOT, folder))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

try:
    import wandb
except ImportError:
    wandb = None

from sign_data import NUM_FRAMES, SignDataset, feature_dim, read_manifest  # noqa: E402
from sign_model import SignBiLSTM  # noqa: E402

DEFAULT_DATA_ROOT = os.environ.get(
    "ASL_DATA_ROOT",
    "/hpc/gkobea/asl-data"
    if os.environ.get("USER") == "gkobea"
    else os.path.join(ROOT, "data"),
)


def seed_worker(worker_id):
    # Give each DataLoader worker a deterministic NumPy/Python RNG seed for reproducible augmentations
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    # Switch model to eval mode (disables dropout) and compute loss, Top-1, Top-5, and per-word accuracy
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    loss, top1, top5, total = 0.0, 0, 0, 0
    word_total, word_correct = np.zeros(num_classes, int), np.zeros(num_classes, int)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += loss_fn(logits, y).item()
        ranked = logits.topk(min(5, num_classes), dim=1).indices
        hit1 = ranked[:, 0] == y
        top1 += hit1.sum().item()
        top5 += (ranked == y[:, None]).any(dim=1).sum().item()
        total += len(y)
        for label, hit in zip(y.tolist(), hit1.tolist()):
            word_total[label] += 1
            word_correct[label] += hit
    return {
        "loss": loss / total,
        "top1": top1 / total,
        "top5": top5 / total,
        "clips": total,
        "word_total": word_total,
        "word_correct": word_correct,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="clips per split, for a quick test")
    ap.add_argument("--allow-missing", action="store_true",
                    help="train even if some keypoint files do not exist yet (testing only)")
    # Ablation switches: --features hand, --strong-augment, --pooling attention, --dropout 0.3/0.5
    ap.add_argument("--features", choices=["base", "hand"], default="base")
    ap.add_argument("--strong-augment", action="store_true")
    ap.add_argument("--pooling", choices=["mean", "attention"], default="mean")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--no-test", action="store_true",
                    help="do not load or score the test set (use this while comparing models)")
    ap.add_argument("--wandb", action="store_true",
                    help="log training and validation curves to CoreWeave Forge (Weights & Biases)")
    ap.add_argument("--wandb-project", default="cs366-asl-240",
                    help="Weights & Biases project name")
    args = ap.parse_args()

    # Lock seeds across Python, NumPy, and PyTorch for reproducible ablation runs (s42, s43, s44)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Load manifest and build signer-disjoint train / val / test datasets in memory
    rows, words = read_manifest(args.data_root)
    data_opts = dict(limit=args.limit, feature_set=args.features)
    train_set = SignDataset(rows, args.data_root, "train", train=True,
                            strong=args.strong_augment, **data_opts)
    val_set = SignDataset(rows, args.data_root, "val", **data_opts)
    test_set = None if args.no_test else SignDataset(rows, args.data_root, "test", **data_opts)
    missing = train_set.missing + val_set.missing + (test_set.missing if test_set else 0)
    print(f"{len(words)} words | train {len(train_set)}, val {len(val_set)}, "
          f"test {len(test_set) if test_set else 'not used'} "
          f"| {missing} clips without keypoints", flush=True)
    if missing and not args.allow_missing:
        raise SystemExit("Extraction is not finished. Wait for it, or pass --allow-missing to test.")

    common = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        worker_init_fn=seed_worker,
    )
    # Use WeightedRandomSampler on train so all 240 classes are sampled equally despite clip-count skew
    train_loader = DataLoader(
        train_set,
        sampler=train_set.balanced_sampler(),
        drop_last=len(train_set) >= args.batch_size,
        **common,
    )
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common) if test_set else None

    out_dir = os.path.join(args.data_root, "runs", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(words, f, indent=2)

    # Instantiate SignBiLSTM (~2.96M params with hand features + attention pooling)
    model = SignBiLSTM(
        len(words),
        input_size=feature_dim(args.features),
        dropout=args.dropout,
        pooling=args.pooling,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,}", flush=True)

    wb_run = None
    if args.wandb:
        if wandb is None:
            raise SystemExit("--wandb was passed, but wandb is not installed. Run: pip install wandb")
        wb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            dir=out_dir,
            config={
                **vars(args),
                "num_words": len(words),
                "num_frames": NUM_FRAMES,
                "feature_dim": feature_dim(args.features),
                "parameters": num_params,
            },
        )

    # Loss (label smoothing 0.1), decoupled AdamW optimizer, and OneCycleLR (10% warmup -> cosine decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1
    )

    best_path = os.path.join(out_dir, "best.pt")
    best_top1, best_epoch = -1.0, 0
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            # Clip gradient L2 norm to 5.0 to prevent exploding gradients in the 2-layer BiLSTM
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()  # OneCycleLR updates learning rate every batch step
            train_loss += loss.item() * len(y)
            seen += len(y)

        # Evaluate on validation set after each epoch
        val = evaluate(model, val_loader, device, len(words))
        ep_train_loss = train_loss / seen
        history.append({
            "epoch": epoch,
            "train_loss": ep_train_loss,
            "val_loss": val["loss"],
            "val_top1": val["top1"],
            "val_top5": val["top5"],
        })
        if wb_run is not None:
            wb_run.log(
                {
                    "epoch": epoch,
                    "train_loss": ep_train_loss,
                    "val_loss": val["loss"],
                    "val_top1": val["top1"],
                    "val_top5": val["top5"],
                    "lr": optimizer.param_groups[0]["lr"],
                },
                step=epoch,
            )
        print(
            f"Epoch {epoch}/{args.epochs} | train loss {ep_train_loss:.3f} | val loss {val['loss']:.3f} "
            f"| val top-1 {val['top1']:.3f} top-5 {val['top5']:.3f} | {(time.time() - start) / 60:.1f} min",
            flush=True,
        )

        # Checkpoint best validation Top-1 model; stop early if no gain for `patience` (15) epochs
        if val["top1"] > best_top1:
            best_top1, best_epoch = val["top1"], epoch
            torch.save(model.state_dict(), best_path)
        elif epoch - best_epoch >= args.patience:
            print("Early stopping.", flush=True)
            break

    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Reload best validation checkpoint and run the single held-out evaluation on unseen test signers
    model.load_state_dict(torch.load(best_path, map_location=device))
    val = evaluate(model, val_loader, device, len(words))
    test = evaluate(model, test_loader, device, len(words)) if test_loader else None

    # Save per-word accuracy breakdown across all 240 glosses
    if test:
        with open(os.path.join(out_dir, "per_word.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["word", "test_clips", "test_correct", "test_top1"])
            for i, word in enumerate(words):
                n = int(test["word_total"][i])
                writer.writerow([
                    word,
                    n,
                    int(test["word_correct"][i]),
                    round(test["word_correct"][i] / n, 4) if n else "",
                ])

    # Save full experiment metadata + metrics (used later by load_run() to rebuild the model)
    keep = ("loss", "top1", "top5", "clips")
    results = {
        "best_epoch": best_epoch,
        "num_words": len(words),
        "num_frames": NUM_FRAMES,
        "feature_dim": feature_dim(args.features),
        "train_clips": len(train_set),
        "missing_clips": missing,
        "minutes": round((time.time() - start) / 60, 1),
        "val": {k: val[k] for k in keep},
        "test": {k: test[k] for k in keep} if test else None,
        "args": vars(args),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if wb_run is not None:
        wb_run.summary["best_epoch"] = best_epoch
        wb_run.summary["best_val_top1"] = val["top1"]
        wb_run.summary["best_val_top5"] = val["top5"]
        if test:
            wb_run.summary["test_loss"] = test["loss"]
            wb_run.summary["test_top1"] = test["top1"]
            wb_run.summary["test_top5"] = test["top5"]
        wb_run.finish()

    summary = f"Best epoch {best_epoch} | val top-1 {val['top1']:.4f} top-5 {val['top5']:.4f}"
    if test:
        summary += f" | TEST top-1 {test['top1']:.4f} top-5 {test['top5']:.4f}"
    print(summary, flush=True)
    print(f"Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()