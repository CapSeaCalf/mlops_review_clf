"""CLI-скрипт для інференсу навченої моделі BiGRUClassifier.

Приклади запуску:
    python scripts/predict.py --text "great sound but battery is bad" "central bank raised rates"
    python scripts/predict.py --input data/samples/sample_reviews.csv --output reports/sample_preds.csv
    python scripts/predict.py   # інтерактивний режим
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import load_config
from src.predictor import SentimentPredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs/config.yaml"))
    ap.add_argument("--model", type=str, default=None, help="шлях до .pt чекпоїнту (перевизначає config)")
    ap.add_argument("--text", nargs="+", default=None, help="один або кілька текстів для класифікації")
    ap.add_argument("--input", type=str, default=None, help="шлях до вхідного CSV файлу")
    ap.add_argument("--text-col", type=str, default=None, help="назва колонки з текстом у CSV")
    ap.add_argument("--output", type=str, default=None, help="шлях для збереження результатів у CSV")
    ap.add_argument("--ood-thr", type=float, default=None, help="поріг ентропії для OOD (за замовчуванням із чекпоїнту)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_path = Path(args.model) if args.model else (ROOT / cfg.paths["model_artifact"])
    if not model_path.exists():
        raise FileNotFoundError(f"Чекпоїнт моделі не знайдено: {model_path}")

    predictor = SentimentPredictor(
        model_path=model_path,
        device=cfg.inference["device"],
        ood_thr=args.ood_thr,
    )
    print(f"Модель завантажена: {model_path.name} | device={predictor.device} | OOD_THR={predictor.ood_thr:.2f}")

    # 1. Режим переданих фраз через --text
    if args.text:
        preds = predictor.predict(args.text, batch_size=cfg.inference["batch_size"], preprocess=cfg.inference["preprocess"])
        print(json.dumps(preds, ensure_ascii=False, indent=2))
        return

    # 2. Пакетний режим для CSV через --input
    if args.input:
        in_path = Path(args.input)
        df = pd.read_csv(in_path)
        col = args.text_col or cfg.data["text_col"]
        if col not in df.columns:
            raise ValueError(f"Колонка '{col}' відсутня у {in_path}. Доступні: {list(df.columns)}")

        texts = df[col].fillna("").astype(str).tolist()
        preds = predictor.predict(texts, batch_size=cfg.inference["batch_size"], preprocess=cfg.inference["preprocess"])

        df["pred_label"] = [p["label"] for p in preds]
        df["pred_is_ood"] = [p["is_ood"] for p in preds]
        df["pred_entropy"] = [p["entropy"] for p in preds]
        for cls_name in predictor.classes:
            df[f"prob_{cls_name}"] = [p["probs"][cls_name] for p in preds]

        out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_preds.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Оброблено {len(df)} рядків -> {out_path}")
        print("Розподіл прогнозів:", df["pred_label"].value_counts().to_dict())
        return

    # 3. Інтерактивний режим у терміналі
    print("Вводь текст для перевірки (порожній рядок — вихід):")
    while True:
        raw = input("> ").strip()
        if not raw:
            break
        res = predictor.predict([raw], preprocess=True)[0]
        print(
            f"  [{res['label'].upper()}] H={res['entropy']:.3f} | "
            f"neg={res['probs']['negative']:.3f}, neu={res['probs']['neutral']:.3f}, pos={res['probs']['positive']:.3f}\n"
        )


if __name__ == "__main__":
    main()