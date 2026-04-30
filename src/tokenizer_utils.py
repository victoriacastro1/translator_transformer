import re


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def normalize_text(text, lowercase=True):
    text = "" if text is None else str(text)
    text = re.sub(r"\s+", " ", text).strip()
    if lowercase:
        text = text.lower()
    return text


def tokenize(text):
    """Simple word/punctuation tokenizer. It does not use pretrained models."""
    return TOKEN_PATTERN.findall(text)
