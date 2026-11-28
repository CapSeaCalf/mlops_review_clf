"""Робить малий семпл для швидких тестів: data/samples/sample_reviews.csv (його МОЖНА комітити).
Береться по N рядків на кожен клас (0, 1, 2 та OOD -1) + усі ручні/синтетичні фрази, якщо є колонка src.

Приклад запуску:
    python scripts/make_sample.py --n 100
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs/config.yaml"))
    ap.add_argument("--n", type=int, default=100, help="рядків на кожен клас (включно з OOD)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ood_idx = cfg.data["ood_idx"]  # -1
    target_classes = [0, 1, 2, ood_idx]

    src_path = ROOT / cfg.paths.get("labeled_data", "data/processed/labeled.csv")
    dst_path = ROOT / cfg.paths["sample_data"]

    df = pd.read_csv(src_path)

    # Якщо є колонка src (csv / hand / syn / ood), відділяємо базові дані від ручних тестових фраз
    if "src" in df.columns:
        base_df = df[df["src"].isin(["csv", "ood"])]
        extra_df = df[~df["src"].isin(["csv", "ood"])]
    else:
        base_df = df
        extra_df = df.iloc[0:0]

    parts = []
    for c in target_classes:
        sub = base_df[base_df["y_final"] == c]
        if len(sub) > 0:
            parts.append(sub.sample(min(args.n, len(sub)), random_state=args.seed))

    out = pd.concat(parts + [extra_df], ignore_index=True)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst_path, index=False)

    dist = out["y_final"].value_counts().to_dict()
    print(f"Збережено {len(out)} рядків -> {dst_path} | розподіл y_final: {dist}")


if __name__ == "__main__":
    main()