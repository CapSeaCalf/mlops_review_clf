import re
import numpy as np

try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    _lemmatizer = WordNetLemmatizer()
except Exception:
    _lemmatizer = None

_CONTRACTIONS = {
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bcan't\b": "can not",
    r"\bcannot\b": "can not",
    r"\bwon't\b": "will not",
    r"\bwouldn't\b": "would not",
    r"\bcouldn't\b": "could not",
    r"\bshouldn't\b": "should not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bhaven't\b": "have not",
    r"\bhasn't\b": "has not",
    r"\bhadn't\b": "had not",
}


def clean_text(t: str, lemmatize: bool = True) -> str:
    """Нижній регістр, розгортання заперечень, лише літери a-z, без 1-символьних токенів (крім 'i')."""
    t = str(t).lower().replace("’", "'")
    for pattern, repl in _CONTRACTIONS.items():
        t = re.sub(pattern, repl, t)

    t = re.sub(r"[^a-z]+", " ", t)
    words = [w for w in t.split() if len(w) > 1 or w == "i"]
    if lemmatize and _lemmatizer is not None:
        words = [_lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def categorical_entropy(probs, normalize: bool = True):
    """Нормована ентропія Шеннона для розподілу [N, K] у діапазоні [0, 1]."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0)
    h = -(probs * np.log2(probs)).sum(axis=-1)
    if normalize:
        h /= np.log2(probs.shape[-1])
    return h


def majority_vote(votes):
    counts = np.stack([(votes == c).sum(1) for c in range(3)], axis=1)
    return np.where(counts.max(1) >= 2, counts.argmax(1), 1)


def vote_bucket(votes):
    n_distinct = np.array([len(set(v)) for v in votes])
    return np.select([n_distinct == 1, n_distinct == 2], ["unanimous", "majority"], default="split")


def make_target_vectors(
    y_idx,
    num_classes: int = 3,
    ood_idx: int = -1,
    q_mean=None,
    soft: bool = False,
    smoothing: float = 0.0,
):
    """Формує таргети [N, 3]: one-hot/soft для класів і [1/3, 1/3, 1/3] для OOD."""
    y_idx = np.asarray(y_idx, dtype=int)
    targets = np.zeros((len(y_idx), num_classes), dtype=np.float32)

    is_ood = y_idx == ood_idx
    targets[is_ood] = 1.0 / num_classes

    in_dist = ~is_ood
    if soft and q_mean is not None:
        q = np.clip(np.asarray(q_mean, dtype=np.float32)[in_dist], 0.0, 1.0)
        p_neg = np.maximum(0.0, 1.0 - 2.0 * q)
        p_pos = np.maximum(0.0, 2.0 * q - 1.0)
        p_neu = 1.0 - np.abs(2.0 * q - 1.0)
        targets[in_dist] = np.stack([p_neg, p_neu, p_pos], axis=1)
    else:
        for c in range(num_classes):
            targets[y_idx == c] = np.eye(num_classes, dtype=np.float32)[c]
        if smoothing > 0.0:
            targets[in_dist] = (1.0 - smoothing) * targets[in_dist] + smoothing / num_classes

    return targets


def predict_student(probs, ood_entropy_thr: float | None = None, ood_idx: int = -1):
    probs = np.asarray(probs)
    preds = probs.argmax(axis=-1)
    if ood_entropy_thr is not None:
        is_ood = categorical_entropy(probs, normalize=True) >= ood_entropy_thr
        preds = np.where(is_ood, ood_idx, preds)
    return preds