"""Автоматичний аналіз метрик навчання з results.csv та відправка звітів у MLflow (ЛР №3–4)."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = ArgumentParser(description="Analyze training metrics from results.csv")
    parser.add_argument("--results", type=str, required=True, help="Шлях до results.csv")
    parser.add_argument("--output-dir", type=str, default="artifacts/lab04/metrics", help="Папка для звітів і графіків")
    parser.add_argument("--mlflow-run-id", type=str, default=None, help="ID запуску MLflow для прикріплення артефактів")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"Файл метрик не знайдено: {results_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    best_idx = df["val_f1_macro_3c"].idxmax()
    last_idx = df.index[-1]
    best_row = df.loc[best_idx]
    last_row = df.loc[last_idx]

    summary = {
        "best_epoch_by_val_f1_macro_3c": int(best_row["epoch"]),
        "last_epoch": int(last_row["epoch"]),
        "best_metrics": {
            "val_f1_macro_3c": float(best_row["val_f1_macro_3c"]),
            "val_acc_3c": float(best_row["val_acc_3c"]),
            "val_loss": float(best_row["val_loss"]),
            "train_loss": float(best_row["train_loss"]),
        },
        "last_epoch_metrics": {
            "val_f1_macro_3c": float(last_row["val_f1_macro_3c"]),
            "val_acc_3c": float(last_row["val_acc_3c"]),
            "val_loss": float(last_row["val_loss"]),
            "train_loss": float(last_row["train_loss"]),
        },
    }

    json_path = output_dir / "metrics_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = [
        {"stage": "best_epoch", "epoch": summary["best_epoch_by_val_f1_macro_3c"], **summary["best_metrics"]},
        {"stage": "last_epoch", "epoch": summary["last_epoch"], **summary["last_epoch_metrics"]},
    ]
    csv_path = output_dir / "metrics_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    plt.figure(figsize=(8, 4.5))
    plt.plot(df["epoch"], df["val_f1_macro_3c"], marker="o", label="Val Macro-F1 (3c)")
    plt.plot(df["epoch"], df["val_acc_3c"], marker="s", label="Val Accuracy (3c)")
    plt.xlabel("Epoch")
    plt.ylabel("Metric Value")
    plt.title("Validation F1 & Accuracy during training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "f1_acc_plot.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    plt.plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_plot.png", dpi=150)
    plt.close()

    print(f"Збережено звіт: {json_path} та {csv_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    run_id = args.mlflow_run_id
    if not run_id:
        meta_path = results_path.parent / "run_metadata.json"
        if meta_path.exists():
            run_id = json.loads(meta_path.read_text(encoding="utf-8")).get("mlflow_run_id")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if run_id and tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifacts(str(output_dir), artifact_path="analysis")
        print(f"Артефакти аналізу прикріплено до MLflow Run {run_id} (artifact_path='analysis')")


if __name__ == "__main__":
    main()