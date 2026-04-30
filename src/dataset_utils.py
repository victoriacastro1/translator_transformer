import random

from datasets import load_dataset

from src.tokenizer_utils import normalize_text, tokenize


def load_translation_dataset(dataset_name, dataset_config, split="train"):
    return load_dataset(dataset_name, dataset_config, split=split)


def load_opus_books(dataset_name, dataset_config):
    return load_translation_dataset(dataset_name, dataset_config, split="train")


def limit_dataset(dataset, max_samples):
    if max_samples is None or max_samples <= 0:
        return dataset
    sample_count = min(max_samples, len(dataset))
    return dataset.select(range(sample_count))


def load_configured_dataset(dataset_config, max_samples=None, split="train"):
    dataset = load_translation_dataset(
        dataset_config["name"],
        dataset_config["config"],
        split=split,
    )
    return limit_dataset(dataset, max_samples)


def extract_translation_pairs(dataset, src_lang, tgt_lang, dataset_source=None, include_source=False):
    pairs = []
    for row in dataset:
        translation = row.get("translation", {})
        src_text = translation.get(src_lang)
        tgt_text = translation.get(tgt_lang)
        if include_source:
            pairs.append((src_text, tgt_text, dataset_source))
        else:
            pairs.append((src_text, tgt_text))
    return pairs


def pair_texts(pair):
    return pair[0], pair[1]


def clean_pair(pair, lowercase=True):
    src_text, tgt_text = pair_texts(pair)
    src_text = normalize_text(src_text, lowercase=lowercase)
    tgt_text = normalize_text(tgt_text, lowercase=lowercase)
    if not src_text or not tgt_text:
        return None
    if len(pair) >= 3:
        return src_text, tgt_text, pair[2]
    return src_text, tgt_text


def clean_pairs(pairs, lowercase=True):
    cleaned = []
    for pair in pairs:
        item = clean_pair(pair, lowercase=lowercase)
        if item is not None:
            cleaned.append(item)
    return cleaned


def filter_by_length(pairs, max_length):
    filtered = []
    for pair in pairs:
        src_text, tgt_text = pair_texts(pair)
        if len(tokenize(src_text)) <= max_length and len(tokenize(tgt_text)) <= max_length:
            filtered.append(pair)
    return filtered


def deduplicate_pairs(pairs):
    deduplicated = []
    seen = set()
    for pair in pairs:
        src_text, tgt_text = pair_texts(pair)
        key = (src_text, tgt_text)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(pair)
    return deduplicated


def shuffle_pairs(pairs, seed=42):
    pairs = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs


def split_train_val(pairs, validation_ratio=0.1, seed=42):
    pairs = shuffle_pairs(pairs, seed=seed)
    val_size = max(1, int(len(pairs) * validation_ratio))
    val_pairs = pairs[:val_size]
    train_pairs = pairs[val_size:]
    return train_pairs, val_pairs


def split_train_val_test(pairs, validation_ratio=0.1, test_ratio=0.1):
    pairs = list(pairs)
    total = len(pairs)
    test_size = max(1, int(total * test_ratio)) if total else 0
    val_size = max(1, int(total * validation_ratio)) if total else 0
    test_pairs = pairs[:test_size]
    val_pairs = pairs[test_size : test_size + val_size]
    train_pairs = pairs[test_size + val_size :]
    return train_pairs, val_pairs, test_pairs


def limit_samples(pairs, max_samples):
    if max_samples is None or max_samples <= 0:
        return pairs
    return pairs[:max_samples]
