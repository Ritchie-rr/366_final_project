"""Upload existing <run-dir>/history.csv + results.json runs to CoreWeave Forge (W&B)."""
import argparse
import csv
import json
import os
import wandb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--project", default="cs366-asl-240")
    args = ap.parse_args()

    with open(os.path.join(args.run_dir, "results.json")) as f:
        results = json.load(f)

    run_name = os.path.basename(os.path.normpath(args.run_dir))
    run = wandb.init(
        project=args.project,
        name=run_name,
        dir=args.run_dir,
        config=results.get("args", {}),
    )

    with open(os.path.join(args.run_dir, "history.csv"), newline="") as f:
        for row in csv.DictReader(f):
            ep = int(row["epoch"])
            run.log(
                {
                    "epoch": ep,
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "val_top1": float(row["val_top1"]),
                    "val_top5": float(row["val_top5"]),
                },
                step=ep,
            )

    run.summary["best_epoch"] = results.get("best_epoch")
    if results.get("val"):
        run.summary["best_val_top1"] = results["val"]["top1"]
        run.summary["best_val_top5"] = results["val"]["top5"]
    if results.get("test"):
        run.summary["test_top1"] = results["test"]["top1"]
        run.summary["test_top5"] = results["test"]["top5"]
    run.finish()


if __name__ == "__main__":
    main()
