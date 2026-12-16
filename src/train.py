"""Навчання BiGRUClassifier з підтримкою OOD Outlier Exposure,
калібруванням OOD_THR на валідації, збереженням артефактів для деплою/DVC
та інтеграцією з MLflow Tracking Server.

Приклади запуску:
    python src/train.py
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python src/train.py --sample --no-fasttext --epochs 10 --name bigru_mlflow_exp01 --keep-prod-model
"""
import argparse
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import load_config
from src.model import BiGRUClassifier
from src.preprocessing import categorical_entropy, make_target_vectors, predict_student


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_info(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def get_git_dirty() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return "unknown"
    return str(bool(result.stdout.strip())).lower()


class ReviewDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, stoi: dict, cfg, apply_smoothing: bool = False):
        unk_idx = cfg.data["unk_idx"]
        num_classes = len(cfg.data["classes"])
        ood_idx = cfg.data["ood_idx"]

        self.ids = [
            torch.tensor([stoi.get(t, unk_idx) for t in toks] or [unk_idx], dtype=torch.long)
            for toks in frame["tokens"]
        ]
        self.cls = torch.tensor(frame["y_final"].values, dtype=torch.long)

        target_vecs = make_target_vectors(
            y_idx=frame["y_final"].values,
            num_classes=num_classes,
            ood_idx=ood_idx,
            q_mean=frame["q_bar"].values if "q_bar" in frame else None,
            soft=(cfg.teachers["label_mode"] == "soft"),
            smoothing=cfg.training["label_smoothing"] if apply_smoothing else 0.0,
        )
        self.targets = torch.tensor(target_vecs, dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.targets[i], self.cls[i]


def make_collate_fn(pad_idx: int):
    def collate_fn(batch):
        seqs, targets, cls = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        padded = pad_sequence(seqs, batch_first=True, padding_value=pad_idx)
        return padded, lengths, torch.stack(targets), torch.stack(cls)
    return collate_fn


def build_embeddings(stoi: dict, cfg, seed: int, use_fasttext: bool = True) -> torch.Tensor:
    vocab_size = len(stoi)
    emb_dim = cfg.embeddings["dim"]
    pad_idx = cfg.data["pad_idx"]

    rng = np.random.RandomState(seed)
    emb_matrix = rng.normal(0, 0.1, (vocab_size, emb_dim)).astype("float32")
    emb_matrix[pad_idx] = 0.0

    if use_fasttext:
        import gensim.downloader as api
        print(f"Завантаження ембедингів {cfg.embeddings['name']}...")
        ft = api.load(cfg.embeddings["name"])
        found = 0
        for word, i in stoi.items():
            if i >= 2 and word in ft:
                emb_matrix[i] = ft[word]
                found += 1
        print(f"Знайдено в FastText: {found}/{max(vocab_size - 2, 1)} ({found / max(vocab_size - 2, 1):.1%})")
        del ft
    else:
        print("Режим --no-fasttext: використано випадкову ініціалізацію ембедингів.")

    return torch.tensor(emb_matrix)


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    return torch.cat([
        torch.softmax(model(x.to(device), l), dim=-1).cpu()
        for x, l, _, _ in loader
    ]).numpy()


def evaluate_split(probs: np.ndarray, y_true: np.ndarray, ood_idx: int, ood_thr: float) -> dict:
    in_mask = (y_true != ood_idx)
    ood_mask = ~in_mask

    probs_in = probs[in_mask]
    y_in = y_true[in_mask]
    pred_in = probs_in.argmax(axis=-1)

    f = f1_score(y_in, pred_in, average=None, labels=[0, 1, 2], zero_division=0)
    eps = 1e-7
    ce_loss_in = float(-np.mean(np.log(probs_in[np.arange(len(y_in)), y_in] + eps)))

    ent = categorical_entropy(probs, normalize=True)
    ood_recall = float((ent[ood_mask] >= ood_thr).mean()) if ood_mask.any() else 0.0
    in_kept = float((ent[in_mask] < ood_thr).mean())

    metrics = {
        "f1_macro_3c": float(f.mean()),
        "f1_neg": float(f[0]),
        "f1_neu": float(f[1]),
        "f1_pos": float(f[2]),
        "acc_3c": float(accuracy_score(y_in, pred_in)),
        "ce_loss": ce_loss_in,
        "ood_recall": ood_recall,
        "in_kept": in_kept,
    }

    if ood_mask.any():
        ood_true = ood_mask.astype(int)
        ood_pred = (ent >= ood_thr).astype(int)
        metrics["ood_f1"] = float(f1_score(ood_true, ood_pred, zero_division=0))
        metrics["ood_auc"] = float(roc_auc_score(ood_true, ent))

        pred_full = predict_student(probs, ood_entropy_thr=ood_thr, ood_idx=ood_idx)
        metrics["f1_macro_4c"] = float(f1_score(y_true, pred_full, average="macro", zero_division=0))
        metrics["acc_4c"] = float(accuracy_score(y_true, pred_full))

    return metrics


def calibrate_ood_threshold(probs_val: np.ndarray, y_val: np.ndarray, ood_idx: int, fallback_thr: float) -> float:
    in_mask = (y_val != ood_idx)
    if in_mask.all():
        return fallback_thr

    ood_true = (~in_mask).astype(int)
    ent_val = categorical_entropy(probs_val, normalize=True)
    grid = np.round(np.arange(0.50, 0.99, 0.02), 2)
    best_f1, best_thr = -1.0, fallback_thr
    for t in grid:
        f1_ood = f1_score(ood_true, (ent_val >= t).astype(int), zero_division=0)
        if f1_ood > best_f1:
            best_f1, best_thr = f1_ood, float(t)
    return best_thr


def save_confusion_matrices(y_true: np.ndarray, probs: np.ndarray, ood_idx: int, classes: list[str], out_dir: Path) -> None:
    in_mask = (y_true != ood_idx)
    y_in = y_true[in_mask]
    pred_in = probs[in_mask].argmax(axis=-1)

    cm = confusion_matrix(y_in, pred_in, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix (Test, 3 classes)")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    cm_norm = confusion_matrix(y_in, pred_in, labels=list(range(len(classes))), normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm_norm, display_labels=classes).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title("Normalized Confusion Matrix (Test, 3 classes)")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_normalized.png", dpi=150)
    plt.close(fig)


def log_training_metrics_to_mlflow(mlflow, run_dir: Path) -> None:
    results_path = run_dir / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(results_path)

    df = pd.read_csv(results_path)
    metric_cols = ["train_loss", "val_loss", "val_f1_macro_3c", "val_acc_3c", "val_f1_neg", "val_f1_neu", "val_f1_pos", "ood_recall"]
    available_cols = [c for c in metric_cols if c in df.columns]

    for index, row in df.iterrows():
        epoch = int(row["epoch"]) if "epoch" in df.columns else index + 1
        for col in available_cols:
            value = float(row[col])
            if math.isfinite(value):
                mlflow.log_metric(col, value, step=epoch)

    if "val_f1_macro_3c" in df.columns:
        best_idx = df["val_f1_macro_3c"].idxmax()
        mlflow.log_metric("best_val_f1_macro_3c", float(df.loc[best_idx, "val_f1_macro_3c"]))
        mlflow.log_metric("best_epoch", int(df.loc[best_idx, "epoch"]))


def log_training_artifacts_to_mlflow(mlflow, run_dir: Path) -> None:
    artifact_files = {
        "results.csv": "metrics",
        "confusion_matrix.png": "plots",
        "confusion_matrix_normalized.png": "plots",
        "args.yaml": "metadata",
        "run_metadata.json": "metadata",
    }
    for filename, destination in artifact_files.items():
        path = run_dir / filename
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path=destination)

    for filename in ["best.pt", "last.pt"]:
        path = run_dir / "weights" / filename
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path="model")


def main():
    ap = argparse.ArgumentParser(description="Automated BiGRU training with experiment tracking & MLflow")
    ap.add_argument("--config", type=str, default=str(ROOT / "configs/config.yaml"))
    ap.add_argument("--sample", action="store_true", help="навчання на data/samples/sample_reviews.csv")
    ap.add_argument("--no-fasttext", action="store_true", help="без завантаження FastText (для тестів)")
    ap.add_argument("--epochs", type=int, default=None, help="перевизначити кількість епох")
    ap.add_argument("--batch-size", type=int, default=None, help="перевизначити batch size")
    ap.add_argument("--lr", type=float, default=None, help="перевизначити learning rate")
    ap.add_argument("--project", type=str, default="runs/lab04_script", help="базова папка для експериментів")
    ap.add_argument("--name", type=str, default=None, help="назва експерименту")
    ap.add_argument("--keep-prod-model", action="store_true", help="не перезаписувати models/sentiment_gru.pt")
    ap.add_argument("--mlflow", action="store_true", help="увімкнути логування в MLflow (також активується через MLFLOW_TRACKING_URI)")
    ap.add_argument("--experiment-name", type=str, default="Review-Sentiment-BiGRU-Automated", help="назва експерименту в MLflow")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg.project["seed"]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_name = args.name or f"bigru_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / args.project / exp_name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    data_path = ROOT / (cfg.paths["sample_data"] if args.sample else cfg.paths.get("labeled_data", "data/processed/labeled.csv"))
    df = pd.read_csv(data_path)

    gold_path = ROOT / cfg.paths["gold_labeled"]
    if gold_path.exists():
        gold_ids = set(pd.read_csv(gold_path)["id"].astype(int))
        df = df[~df.index.isin(gold_ids)].reset_index(drop=True)

    text_col = cfg.data["text_col"]
    max_len = cfg.data["max_len"]
    ood_idx = cfg.data["ood_idx"]
    classes = cfg.data["classes"]
    num_classes = len(classes)

    df["tokens"] = df[text_col].astype(str).str.split().str[:max_len]

    test_size = cfg.data["test_size"]
    val_size = cfg.data["val_size"]
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df["y_final"], random_state=seed)
    train_df, val_df = train_test_split(
        train_df, test_size=val_size / (1.0 - test_size), stratify=train_df["y_final"], random_state=seed
    )
    print(f"Дані ({data_path.name}): train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | device={device}")

    is_ood_train = (train_df["y_final"] == ood_idx)
    counter = Counter(tok for toks in train_df.loc[~is_ood_train, "tokens"] for tok in toks)
    min_freq = 1 if args.sample else cfg.data["min_freq"]
    itos = ["<pad>", "<unk>"] + [w for w, c in counter.most_common() if c >= min_freq]
    stoi = {w: i for i, w in enumerate(itos)}
    vocab_size = len(itos)
    print(f"Vocab size: {vocab_size}")

    emb_matrix = build_embeddings(stoi, cfg, seed, use_fasttext=not args.no_fasttext)
    freeze_emb = False if args.no_fasttext else cfg.embeddings["freeze"]

    default_bs = min(cfg.training["batch_size"], max(8, len(train_df) // 4)) if args.sample else cfg.training["batch_size"]
    batch_size = args.batch_size if args.batch_size is not None else default_bs
    lr = args.lr if args.lr is not None else cfg.training["lr"]
    epochs = args.epochs if args.epochs is not None else cfg.training["epochs"]
    collate_fn = make_collate_fn(cfg.data["pad_idx"])

    train_ds = ReviewDataset(train_df, stoi, cfg, apply_smoothing=True)
    val_ds = ReviewDataset(val_df, stoi, cfg, apply_smoothing=False)
    test_ds = ReviewDataset(test_df, stoi, cfg, apply_smoothing=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=(len(train_ds) > batch_size), collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)

    model = BiGRUClassifier(
        vocab_size=vocab_size,
        emb_dim=cfg.embeddings["dim"],
        num_classes=num_classes,
        hidden_size=cfg.model["hidden_size"],
        num_layers=cfg.model["num_layers"],
        head_dims=cfg.model["head_dims"],
        emb_dropout=cfg.model["emb_dropout"],
        rnn_dropout=cfg.model["rnn_dropout"],
        head_dropout=cfg.model["head_dropout"],
        norm=cfg.model["norm"],
        freeze_emb=freeze_emb,
        pad_idx=cfg.data["pad_idx"],
        emb_matrix=emb_matrix,
    ).to(device)

    cls_np = train_ds.cls.numpy()
    clean_cls = cls_np[cls_np != ood_idx]
    counts = np.bincount(clean_cls, minlength=num_classes)
    cw = (counts.sum() / (num_classes * np.maximum(counts, 1))) ** cfg.training["weight_power"]
    cw = cw / (cw * counts / counts.sum()).sum()
    weight_lut = torch.tensor(np.append(cw, 1.0), dtype=torch.float32, device=device)

    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        if p_.requires_grad:
            (no_decay if p_.ndim < 2 or "embedding" in n_ else decay).append(p_)

    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.training["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    select_thr = cfg.training["select_entropy_thr"]
    y_val = val_df["y_final"].values
    best_f1, best_state, last_state, bad_epochs = -1.0, None, None, 0
    history_rows = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for x, l, y, c in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False):
            x, y, c = x.to(device), y.to(device), c.to(device)
            w_idx = torch.where(c == ood_idx, torch.tensor(num_classes, device=device), c)
            w = weight_lut[w_idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(x, l)
            loss = (F.cross_entropy(logits, y, reduction="none") * w).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.training["clip_norm"])
            optimizer.step()

            total_loss += loss.item() * len(y)
            n_seen += len(y)

        train_loss = total_loss / max(n_seen, 1)
        probs_val = predict_probs(model, val_loader, device)
        val_m = evaluate_split(probs_val, y_val, ood_idx, select_thr)
        scheduler.step(val_m["f1_macro_3c"])
        last_state = deepcopy(model.state_dict())

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_m["ce_loss"], 6),
            "val_f1_macro_3c": round(val_m["f1_macro_3c"], 6),
            "val_acc_3c": round(val_m["acc_3c"], 6),
            "val_f1_neg": round(val_m["f1_neg"], 6),
            "val_f1_neu": round(val_m["f1_neu"], 6),
            "val_f1_pos": round(val_m["f1_pos"], 6),
            "ood_recall": round(val_m.get("ood_recall", 0.0), 6),
        }
        history_rows.append(row)

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_m['ce_loss']:.4f} | "
            f"val_f1_3c={val_m['f1_macro_3c']:.4f} | ood_rec={val_m.get('ood_recall', 0):.2%}"
        )

        if val_m["f1_macro_3c"] > best_f1 + cfg.training["min_delta"]:
            best_f1, best_state, bad_epochs = val_m["f1_macro_3c"], deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.training["patience"]:
                print(f"Early stopping на епосі {epoch} (best val macro-F1 = {best_f1:.4f})")
                break

    pd.DataFrame(history_rows).to_csv(run_dir / "results.csv", index=False)

    if best_state is not None:
        model.load_state_dict(best_state)

    probs_val = predict_probs(model, val_loader, device)
    ood_thr = calibrate_ood_threshold(probs_val, y_val, ood_idx, cfg.inference["default_ood_thr"])
    val_metrics = evaluate_split(probs_val, y_val, ood_idx, ood_thr)

    probs_test = predict_probs(model, test_loader, device)
    test_metrics = evaluate_split(probs_test, test_df["y_final"].values, ood_idx, ood_thr)

    save_confusion_matrices(test_df["y_final"].values, probs_test, ood_idx, classes, run_dir)

    print(f"\nКалібрований OOD_THR = {ood_thr:.2f}")
    print("TEST метрики:", json.dumps({k: round(v, 4) for k, v in test_metrics.items()}, ensure_ascii=False))

    def make_ckpt(state_dict):
        return {
            "state_dict": state_dict,
            "stoi": stoi,
            "classes": classes,
            "ood_idx": ood_idx,
            "ood_thr": ood_thr,
            "label_mode": cfg.teachers["label_mode"],
            "lemmatize": cfg.data["lemmatize"],
            "config": {
                "VOCAB_SIZE": vocab_size,
                "EMB_DIM": cfg.embeddings["dim"],
                "NUM_CLASSES": num_classes,
                "PAD_IDX": cfg.data["pad_idx"],
                "UNK_IDX": cfg.data["unk_idx"],
                "MAX_LEN": max_len,
                "HIDDEN": cfg.model["hidden_size"],
                "NUM_LAYERS": cfg.model["num_layers"],
                "HEAD_DIMS": list(cfg.model["head_dims"]),
                "EMB_DROPOUT": cfg.model["emb_dropout"],
                "RNN_DROPOUT": cfg.model["rnn_dropout"],
                "HEAD_DROPOUT": cfg.model["head_dropout"],
                "NORM": cfg.model["norm"],
            },
        }

    best_ckpt = make_ckpt(model.state_dict())
    last_ckpt = make_ckpt(last_state if last_state is not None else model.state_dict())

    torch.save(best_ckpt, weights_dir / "best.pt")
    torch.save(last_ckpt, weights_dir / "last.pt")
    shutil.copy2(args.config, run_dir / "args.yaml")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    use_mlflow = args.mlflow or bool(tracking_uri)
    mlflow_run_id = None

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "dataset": str(data_path.relative_to(ROOT)),
        "sample_mode": args.sample,
        "use_fasttext": not args.no_fasttext,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "hidden_size": cfg.model["hidden_size"],
        "num_layers": cfg.model["num_layers"],
        "vocab_size": vocab_size,
        "device": str(device),
        "run_dir": str(run_dir.relative_to(ROOT)),
        "best_model_path": str((weights_dir / "best.pt").relative_to(ROOT)),
        "last_model_path": str((weights_dir / "last.pt").relative_to(ROOT)),
        "best_val_f1_macro_3c": round(best_f1, 6),
        "calibrated_ood_thr": ood_thr,
        "mlflow_run_id": None,
    }
    meta_path = run_dir / "run_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if use_mlflow:
        import mlflow

        if not tracking_uri:
            local_mlflow_dir = ROOT / "data" / "mlflow-local"
            local_mlflow_dir.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{(local_mlflow_dir / 'mlflow.db').as_posix()}"

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(args.experiment_name)

        git_commit = git_info("rev-parse", "HEAD")
        git_branch = git_info("branch", "--show-current")

        with mlflow.start_run(run_name=exp_name) as run:
            mlflow_run_id = run.info.run_id
            metadata["mlflow_run_id"] = mlflow_run_id
            with meta_path.open("w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            mlflow.log_params({
                "model": "BiGRUClassifier",
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "hidden_size": cfg.model["hidden_size"],
                "num_layers": cfg.model["num_layers"],
                "emb_dim": cfg.embeddings["dim"],
                "use_fasttext": not args.no_fasttext,
                "vocab_size": vocab_size,
                "max_len": max_len,
                "seed": seed,
            })

            mlflow.set_tags({
                "dataset.name": data_path.name,
                "dataset.revision": git_commit,
                "git.commit": git_commit,
                "git.branch": git_branch,
                "git.dirty": get_git_dirty(),
                "model.family": "BiGRU",
                "task": "sentiment_classification_ood",
                "environment": "python-script",
                "device": str(device),
            })

            log_training_metrics_to_mlflow(mlflow, run_dir)
            for k, v in test_metrics.items():
                if math.isfinite(float(v)):
                    mlflow.log_metric(f"test_{k}", float(v))
            mlflow.log_metric("calibrated_ood_thr", float(ood_thr))

            log_training_artifacts_to_mlflow(mlflow, run_dir)

        print(f"MLflow Tracking URI: {tracking_uri}")
        print(f"MLflow Run ID: {mlflow_run_id}")

    if not args.keep_prod_model:
        model_path = ROOT / cfg.paths["model_artifact"]
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_ckpt, model_path)
        print(f"Продакшен-модель оновлено -> {model_path}")

        reports_dir = ROOT / cfg.paths["reports_dir"]
        reports_dir.mkdir(parents=True, exist_ok=True)
        with (reports_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump({"ood_thr": ood_thr, "val": val_metrics, "test": test_metrics}, f, indent=2)

    print(f"Артефакти експерименту збережено -> {run_dir}")


if __name__ == "__main__":
    main()