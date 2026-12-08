import re
import unicodedata

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;:\n])\s+")


def normalize_text(text: str, lowercase: bool = True) -> str:
    # NFC is essential for Vietnamese: the same letter can be stored precomposed or decomposed.
    text = unicodedata.normalize("NFC", text)
    if lowercase:
        text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def find_missing_chars(tokenizer, texts) -> list[str]:
    """Characters that the tokenizer maps to <unk> (e.g. Vietnamese letters with diacritics)."""
    chars = sorted({c for t in texts for c in t if not c.isspace()})
    unk = tokenizer.unk_token_id
    missing = []
    for c in chars:
        ids = tokenizer(c, add_special_tokens=False).input_ids
        if not ids or unk in ids:
            missing.append(c)
    return missing


def base_char(c: str) -> str:
    """'ế' -> 'e', 'đ' -> 'd': used to initialise embeddings of new characters."""
    if c in "đĐ":
        return "d" if c == "đ" else "D"
    return unicodedata.normalize("NFD", c)[0]
