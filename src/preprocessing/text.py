from __future__ import annotations

import html
import re
import unicodedata

try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
except Exception:  # pragma: no cover
    ENGLISH_STOP_WORDS = frozenset()

TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_text(
    text: object,
    *,
    remove_stopwords: bool = True,
    min_token_length: int = 2,
) -> str:
    value = html.unescape("" if text is None else str(text))
    value = unicodedata.normalize("NFKC", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"<[^>]+>", " ", value)
    value = value.lower()
    tokens = TOKEN_RE.findall(value)
    if remove_stopwords:
        tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
    tokens = [token for token in tokens if len(token) >= min_token_length]
    return " ".join(tokens)


def tokenize(text: object) -> list[str]:
    return clean_text(text, remove_stopwords=False).split()

