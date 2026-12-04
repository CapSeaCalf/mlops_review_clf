from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from src.model import BiGRUClassifier
from src.preprocessing import categorical_entropy, clean_text, predict_student


class SentimentPredictor:
    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
        ood_thr: float | None = None,
    ):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)

        cfg = ckpt["config"]
        self.stoi: dict[str, int] = ckpt["stoi"]
        self.classes: list[str] = ckpt["classes"]
        self.ood_idx: int = ckpt.get("ood_idx", -1)
        self.ood_thr: float = float(ood_thr if ood_thr is not None else ckpt.get("ood_thr", 0.94))
        self.lemmatize: bool = bool(ckpt.get("lemmatize", True))
        self.max_len: int = int(cfg["MAX_LEN"])
        self.pad_idx: int = int(cfg["PAD_IDX"])
        self.unk_idx: int = int(cfg["UNK_IDX"])
        self.label_map = {**dict(enumerate(self.classes)), self.ood_idx: "ood_noise"}

        self.model = BiGRUClassifier(
            vocab_size=cfg["VOCAB_SIZE"],
            emb_dim=cfg["EMB_DIM"],
            num_classes=cfg["NUM_CLASSES"],
            hidden_size=cfg["HIDDEN"],
            num_layers=cfg["NUM_LAYERS"],
            head_dims=cfg["HEAD_DIMS"],
            emb_dropout=cfg["EMB_DROPOUT"],
            rnn_dropout=cfg["RNN_DROPOUT"],
            head_dropout=cfg["HEAD_DROPOUT"],
            norm=cfg["NORM"],
            freeze_emb=True,
            pad_idx=self.pad_idx,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_probs(self, texts: list[str], batch_size: int = 256, preprocess: bool = True) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(self.classes)), dtype=np.float32)

        prepared = [clean_text(t, lemmatize=self.lemmatize) for t in texts] if preprocess else texts
        ids = [
            torch.tensor(
                [self.stoi.get(w, self.unk_idx) for w in t.split()[: self.max_len]] or [self.unk_idx],
                dtype=torch.long,
            )
            for t in prepared
        ]

        out = []
        for i in range(0, len(ids), batch_size):
            batch = ids[i : i + batch_size]
            lens = torch.tensor([len(s) for s in batch], dtype=torch.long)
            x = pad_sequence(batch, batch_first=True, padding_value=self.pad_idx).to(self.device)
            logits = self.model(x, lens)
            out.append(torch.softmax(logits, dim=-1).cpu())

        return torch.cat(out, dim=0).numpy()

    def predict(
        self,
        texts: list[str],
        ood_thr: float | None = None,
        batch_size: int = 256,
        preprocess: bool = True,
    ) -> list[dict]:
        thr = self.ood_thr if ood_thr is None else float(ood_thr)
        probs = self.predict_probs(texts, batch_size=batch_size, preprocess=preprocess)
        if len(probs) == 0:
            return []

        ent = categorical_entropy(probs, normalize=True)
        pred_idx = predict_student(probs, ood_entropy_thr=thr, ood_idx=self.ood_idx)

        results = []
        for text, p_vec, h_val, idx in zip(texts, probs, ent, pred_idx):
            idx_int = int(idx)
            results.append({
                "text": text,
                "label": self.label_map[idx_int],
                "is_ood": idx_int == self.ood_idx,
                "entropy": round(float(h_val), 4),
                "probs": {
                    cls_name: round(float(p_val), 4)
                    for cls_name, p_val in zip(self.classes, p_vec)
                },
            })
        return results