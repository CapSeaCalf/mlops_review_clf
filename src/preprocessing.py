import re

_lemmatizer = None
_lemmatizer_initialized = False


def _get_lemmatizer():
    global _lemmatizer, _lemmatizer_initialized
    if not _lemmatizer_initialized:
        _lemmatizer_initialized = True
        try:
            import nltk
            from nltk.stem import WordNetLemmatizer

            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            _lemmatizer = WordNetLemmatizer()
        except Exception:
            _lemmatizer = None
    return _lemmatizer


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