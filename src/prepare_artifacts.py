"""Збірка артефактів експерименту у структуру artifacts/lab03 для DVC."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import pandas as pd


def copy_file(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied: {src} -> {dst}")
    else:
        print(f"Skipped missing: {src}")


def main():
    parser = ArgumentParser(description="Prepare experiment artifacts for DVC tracking")
    parser.add_argument("--run-dir", type=str, required=True, help="Шлях до папки експерименту в runs/")
    parser.add_argument("--preds-csv", type=str, required=True, help="Шлях до CSV з результатами інференсу")
    parser.add_argument("--output-dir", type=str, default="artifacts/lab03", help="Цільова папка артефактів")
    parser.add_argument("--max-examples", type=int, default=20, help="Кількість прикладів прогнозів у превʼю")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    preds_csv = Path(args.preds_csv)
    out_dir = Path(args.output_dir)

    if not run_dir.exists():
        raise FileNotFoundError(f"Папку експерименту не знайдено: {run_dir}")
    if not preds_csv.exists():
        raise FileNotFoundError(f"Файл прогнозів не знайдено: {preds_csv}")

    copy_file(run_dir / "weights" / "best.pt", out_dir / "model" / "best.pt")
    copy_file(run_dir / "weights" / "last.pt", out_dir / "model" / "last.pt")
    copy_file(run_dir / "results.csv", out_dir / "metrics" / "results.csv")
    copy_file(run_dir / "confusion_matrix.png", out_dir / "plots" / "confusion_matrix.png")
    copy_file(run_dir / "confusion_matrix_normalized.png", out_dir / "plots" / "confusion_matrix_normalized.png")
    copy_file(run_dir / "args.yaml", out_dir / "metadata" / "args.yaml")
    copy_file(run_dir / "run_metadata.json", out_dir / "metadata" / "run_metadata.json")

    preds_out_dir = out_dir / "predictions"
    preds_out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(preds_csv, preds_out_dir / "sample_predictions.csv")

    df_preds = pd.read_csv(preds_csv).head(args.max_examples)
    preview_json = preds_out_dir / "predictions_preview.json"
    df_preds.to_json(preview_json, orient="records", force_ascii=False, indent=2)
    print(f"Збережено превʼю ({len(df_preds)} прикладів) -> {preview_json}")
    print(f"\nУсі артефакти зібрано у {out_dir}")


if __name__ == "__main__":
    main()