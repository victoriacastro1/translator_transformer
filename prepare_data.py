import csv
from pathlib import Path

import sentencepiece as spm

import config
from src.dataset_utils import (
    clean_pairs,
    deduplicate_pairs,
    extract_translation_pairs,
    filter_by_length,
    limit_dataset,
    limit_samples,
    load_translation_dataset,
    pair_texts,
    shuffle_pairs,
    split_train_val_test,
)
from src.tokenizer_utils import tokenize
from src.vocab import SentencePieceVocabulary, build_vocab


CSV_COLUMNS = ["source_text", "target_text", "dataset_source"]


def dataset_sample_limit(dataset_source):
    if dataset_source == "opus_books":
        return config.MAX_OPUS_BOOKS_SAMPLES
    if dataset_source == "opus_100":
        return config.MAX_OPUS100_SAMPLES
    return None


def load_dataset_pairs(dataset_config):
    dataset = load_translation_dataset(
        dataset_config["name"],
        dataset_config["config"],
        split="train",
    )
    dataset = limit_dataset(dataset, dataset_sample_limit(dataset_config["source"]))
    return extract_translation_pairs(
        dataset,
        config.SRC_LANG,
        config.TGT_LANG,
        dataset_source=dataset_config["source"],
        include_source=True,
    )


def write_pairs_csv(pairs, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for pair in pairs:
            src_text, tgt_text = pair_texts(pair)
            dataset_source = pair[2] if len(pair) >= 3 else ""
            writer.writerow(
                {
                    "source_text": src_text,
                    "target_text": tgt_text,
                    "dataset_source": dataset_source,
                }
            )


def read_pairs_csv(path, include_source=False):
    pairs = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if include_source:
                pairs.append((row["source_text"], row["target_text"], row.get("dataset_source", "")))
            else:
                pairs.append((row["source_text"], row["target_text"]))
    return pairs


def strip_dataset_source(pairs):
    return [pair_texts(pair) for pair in pairs]


def write_sentencepiece_corpus(texts, path):
    with open(path, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(text.replace("\n", " ") + "\n")


def train_sentencepiece_vocab(texts, model_prefix, vocab_size):
    corpus_path = Path(f"{model_prefix}.txt")
    model_path = Path(f"{model_prefix}.model")
    write_sentencepiece_corpus(texts, corpus_path)
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<sos>",
        eos_piece="<eos>",
        hard_vocab_limit=False,
    )
    return SentencePieceVocabulary(model_path)


def prepare_data():
    pairs = []
    for dataset_config in config.DATASETS:
        dataset_pairs = load_dataset_pairs(dataset_config)
        pairs.extend(dataset_pairs)

    pairs = clean_pairs(pairs, lowercase=config.LOWERCASE)
    pairs = filter_by_length(pairs, max_length=config.MAX_LENGTH)
    pairs = deduplicate_pairs(pairs)
    pairs = shuffle_pairs(pairs, seed=config.RANDOM_SEED)
    pairs = limit_samples(pairs, config.MAX_TOTAL_SAMPLES)

    train_records, val_records, test_records = split_train_val_test(
        pairs,
        validation_ratio=config.VALIDATION_RATIO,
        test_ratio=config.TEST_RATIO,
    )
    train_records = limit_samples(train_records, config.MAX_TRAIN_SAMPLES)
    val_records = limit_samples(val_records, config.MAX_VAL_SAMPLES)

    write_pairs_csv(pairs, config.COMBINED_DATA_PATH)
    write_pairs_csv(train_records, config.TRAIN_DATA_PATH)
    write_pairs_csv(val_records, config.VAL_DATA_PATH)
    write_pairs_csv(test_records, config.TEST_DATA_PATH)

    train_pairs = strip_dataset_source(train_records)
    val_pairs = strip_dataset_source(val_records)

    if config.TOKENIZER_TYPE == "sentencepiece":
        checkpoint_dir = Path(config.CHECKPOINT_DIR)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        src_vocab = train_sentencepiece_vocab(
            [src_text for src_text, _ in train_pairs],
            checkpoint_dir / "src_sp",
            config.SENTENCEPIECE_VOCAB_SIZE,
        )
        tgt_vocab = train_sentencepiece_vocab(
            [tgt_text for _, tgt_text in train_pairs],
            checkpoint_dir / "tgt_sp",
            config.SENTENCEPIECE_VOCAB_SIZE,
        )
    else:
        src_tokenized = [tokenize(src_text) for src_text, _ in train_pairs]
        tgt_tokenized = [tokenize(tgt_text) for _, tgt_text in train_pairs]
        src_vocab = build_vocab(src_tokenized, min_freq=config.MIN_FREQ)
        tgt_vocab = build_vocab(tgt_tokenized, min_freq=config.MIN_FREQ)

    return train_pairs, val_pairs, src_vocab, tgt_vocab


if __name__ == "__main__":
    train_pairs, val_pairs, src_vocab, tgt_vocab = prepare_data()
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Validation pairs: {len(val_pairs)}")
    print(f"Source vocab size: {len(src_vocab)}")
    print(f"Target vocab size: {len(tgt_vocab)}")
