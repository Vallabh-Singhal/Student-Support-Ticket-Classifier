"""Text cleaning used consistently at training time and inference time."""

import re

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/digits-noise, collapse whitespace.

    Kept deliberately simple and deterministic (no external NLP download
    required) so the same function can run both during training and inside
    the API/CLI at inference time without any environment mismatch.
    """
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # URLs
    text = re.sub(r"\S+@\S+", " ", text)                # emails
    text = _NON_ALNUM_RE.sub(" ", text)                 # punctuation
    text = _WHITESPACE_RE.sub(" ", text).strip()        # extra whitespace
    return text
