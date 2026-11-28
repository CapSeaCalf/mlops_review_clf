"""Збирає відгуки (локально або з Kaggle), додає OOD-шум із Hugging Face,
проганяє ансамбль трансформерів-суддів (з кешуванням) і зберігає data/processed/labeled.csv.

Приклад запуску:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --config configs/config.yaml
"""
import argparse
import glob
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import load_config
from src.preprocessing import clean_text


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def majority_vote(votes: np.ndarray) -> np.ndarray:
    counts = np.stack([(votes == c).sum(1) for c in range(3)], axis=1)
    return np.where(counts.max(1) >= 2, counts.argmax(1), 1)


def vote_bucket(votes: np.ndarray) -> np.ndarray:
    n_distinct = np.array([len(set(v)) for v in votes])
    return np.select([n_distinct == 1, n_distinct == 2], ["unanimous", "majority"], default="split")


def resolve_raw_csv(raw_path: Path, kaggle_slug: str, text_col: str) -> Path:
    if raw_path.exists():
        return raw_path
    if not kaggle_slug:
        raise FileNotFoundError(f"Файл {raw_path} не знайдено і не задано data.kaggle_dataset у конфігу.")

    import kagglehub

    folder = kagglehub.dataset_download(kaggle_slug)
    hits = glob.glob(os.path.join(folder, "**", raw_path.name), recursive=True)
    if not hits:
        for f in glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True):
            if text_col in pd.read_csv(f, nrows=1).columns:
                hits.append(f)
    if not hits:
        raise FileNotFoundError(f"У {folder} не знайдено CSV з колонкою '{text_col}'")

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df_tmp = pd.read_csv(hits[0])
    df_tmp.to_csv(raw_path, index=False)
    print(f"Збережено копію сирого датасету -> {raw_path}")
    return raw_path


def fetch_ood_sentences(n_samples: int, sources: list[dict], min_words: int, max_words: int, lemmatize: bool, seed: int) -> list[str]:
    rng = random.Random(seed)
    collected = []
    seen = set()

    for src in sources:
        quota = int(round(n_samples * src["share"]))
        if quota <= 0:
            continue
        ds = (
            load_dataset(src["repo"], src["config"], split=src["split"], streaming=True)
            if src.get("config")
            else load_dataset(src["repo"], split=src["split"], streaming=True)
        )
        got = 0
        for row in ds:
            raw_text = str(row.get(src["text_col"], ""))
            for sent in re.split(r"[.!?;\n]+", raw_text):
                cleaned = clean_text(sent, lemmatize=lemmatize)
                n_w = len(cleaned.split())
                if min_words <= n_w <= max_words and cleaned not in seen:
                    seen.add(cleaned)
                    collected.append(cleaned)
                    got += 1
                    if got >= quota:
                        break
            if got >= quota:
                break

    rng.shuffle(collected)
    return collected[:n_samples]


def _norm_labels(d: dict) -> dict:
    mapping = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
    return {mapping.get(k.lower(), k.lower()): v for k, v in d.items()}


def run_teacher_pipe(model_name: str, texts: list[str], batch: int = 64, chunk: int = 1024) -> list[dict]:
    from transformers import pipeline

    pipe = pipeline(
        "text-classification",
        model=model_name,
        top_k=None,
        truncation=True,
        max_length=256,
        device=0 if torch.cuda.is_available() else -1,
    )
    idx = np.argsort([len(t) for t in texts])
    res = [None] * len(texts)
    for s in tqdm(range(0, len(texts), chunk), desc=model_name.split("/")[-1]):
        part = idx[s : s + chunk]
        out = pipe([texts[i] for i in part], batch_size=batch)
        for i, o in zip(part, out):
            res[i] = _norm_labels({d["label"]: d["score"] for d in o})
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def score_teachers(df_in: pd.DataFrame, cfg) -> pd.DataFrame:
    text_col = cfg.data["text_col"]
    cache_path = ROOT / cfg.paths["teacher_cache"]
    cache_cols = cfg.teachers["cache_cols"]
    models = cfg.teachers["models"]

    q_funcs = {
        "q1": lambda d: d["positive"] / (d["positive"] + d["negative"] + 1e-9),
        "q2": lambda d: d["positive"],
        "q3": lambda d: (lambda hi, lo: hi / (hi + lo + 1e-9))(
            sum(v for k, v in d.items() if int(k.split()[0]) >= 4),
            sum(v for k, v in d.items() if int(k.split()[0]) <= 2),
        ),
    }

    cache = None
    if cache_path.exists():
        c_ = pd.read_csv(cache_path)
        if len(c_) == len(df_in) and (c_["text"].astype(str).values == df_in[text_col].values).all():
            cache = c_

    texts_in = df_in[text_col].tolist()
    for col, model_name in models.items():
        if cache is not None and cache_cols[col] in cache:
            print(f"Суддя {col}: завантажено з кешу ({cache_cols[col]})")
            df_in[col] = cache[cache_cols[col]].values
        else:
            res = run_teacher_pipe(model_name, texts_in)
            df_in[col] = [q_funcs[col](d) for d in res]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_cache = pd.DataFrame({cache_cols[c]: df_in[c].values for c in q_funcs})
    out_cache.assign(text=df_in[text_col].values).to_csv(cache_path, index=False)

    Q = df_in[list(q_funcs)].values
    votes = np.where(binary_entropy(Q) >= cfg.teachers["vote_entropy_thr"], 1, np.where(Q >= 0.5, 2, 0))
    df_in["q_bar"] = Q.mean(1)
    df_in["H_bar"] = binary_entropy(df_in["q_bar"].values)
    df_in["vote_label"] = majority_vote(votes)
    df_in["mean_label"] = np.where(df_in["H_bar"] >= cfg.teachers["mean_entropy_thr"], 1, np.where(df_in["q_bar"] >= 0.5, 2, 0))
    df_in["bucket"] = vote_bucket(votes)
    for i, c in enumerate(q_funcs):
        df_in[f"vote_{c}"] = votes[:, i]

    mode = cfg.teachers["label_mode"]
    df_in["y_final"] = df_in["vote_label" if mode == "vote" else "mean_label"].astype(int)
    return df_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs/config.yaml"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg.project["seed"]
    text_col = cfg.data["text_col"]
    ood_idx = cfg.data["ood_idx"]

    # 1. Завантаження та очищення відгуків
    raw_csv = resolve_raw_csv(ROOT / cfg.paths["raw_data"], cfg.data["kaggle_dataset"], text_col)
    raw = pd.read_csv(raw_csv)

    df_in = raw[[text_col]].dropna().copy()
    df_in[text_col] = df_in[text_col].astype(str).str.strip()
    df_in = df_in[df_in[text_col].str.len() > 0].drop_duplicates(subset=text_col).reset_index(drop=True)
    df_in["src"] = "csv"
    df_in["is_ood"] = False
    print(f"Унікальних відгуків: {len(df_in)}")

    # 2. Розмітка відгуків ансамблем суддів
    df_in = score_teachers(df_in, cfg)

    # 3. Генерація OOD-шуму (Outlier Exposure)
    dfs = [df_in]
    if cfg.ood_noise["enabled"]:
        word_lens = df_in[text_col].str.split().str.len()
        n_ood = int(len(df_in) * cfg.ood_noise["ratio"])
        max_words = int(np.clip(word_lens.quantile(cfg.ood_noise["max_words_quantile"]), 10, 30))
        print(f"Фетчимо {n_ood} OOD-речень (довжина {cfg.ood_noise['min_words']}..{max_words} слів)...")

        ood_texts = fetch_ood_sentences(
            n_samples=n_ood,
            sources=cfg.ood_noise["sources"],
            min_words=cfg.ood_noise["min_words"],
            max_words=max_words,
            lemmatize=cfg.data["lemmatize"],
            seed=seed,
        )
        df_ood = pd.DataFrame({
            text_col: ood_texts,
            "src": "ood",
            "is_ood": True,
            "q_bar": 0.5,
            "H_bar": 1.0,
            "bucket": "ood",
            "y_final": ood_idx,
        })
        df_ood = df_ood[~df_ood[text_col].isin(set(df_in[text_col]))]
        dfs.append(df_ood)

    full_df = pd.concat(dfs, ignore_index=True)

    # 4. Збереження обробленого датасету
    out_path = ROOT / cfg.paths.get("labeled_data", "data/processed/labeled.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(out_path, index=False)

    dist = full_df["y_final"].value_counts().to_dict()
    print(f"Збережено {len(full_df)} рядків -> {out_path} | розподіл y_final: {dist}")


if __name__ == "__main__":
    main()