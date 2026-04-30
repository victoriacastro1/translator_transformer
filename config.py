from pathlib import Path

import torch


DATASETS = [
    {"name": "Helsinki-NLP/opus_books", "config": "en-es", "source": "opus_books"},
    {"name": "Helsinki-NLP/opus-100", "config": "en-es", "source": "opus_100"},
]

# Backward-compatible aliases for scripts that still expect a single dataset.
DATASET_NAME = DATASETS[0]["name"]
DATASET_CONFIG = DATASETS[0]["config"]

# Change these two values to train the opposite direction.
SRC_LANG = "en"
TGT_LANG = "es"

LOWERCASE = True
MAX_LENGTH = 60
MIN_FREQ = 2
TOKENIZER_TYPE = "sentencepiece"
SENTENCEPIECE_VOCAB_SIZE = 16000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32 if DEVICE == "cuda" else 16

EMB_SIZE = 512 
NHEAD = 8 
FFN_HID_DIM = 2048 
NUM_ENCODER_LAYERS = 4 
NUM_DECODER_LAYERS = 4 
DROPOUT = 0.1 

NUM_EPOCHS = 10 
LEARNING_RATE = 3e-4
CLIP_GRAD_NORM = 1.0

MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None
MAX_OPUS_BOOKS_SAMPLES = None
MAX_OPUS100_SAMPLES = None
MAX_TOTAL_SAMPLES = None
VALIDATION_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 42

CHECKPOINT_DIR = Path("checkpoints") / f"{SRC_LANG}_{TGT_LANG}_combined"
PROCESSED_DATA_DIR = Path("data") / "processed"
COMBINED_DATA_PATH = PROCESSED_DATA_DIR / f"combined_{SRC_LANG}_{TGT_LANG}.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / f"train_{SRC_LANG}_{TGT_LANG}.csv"
VAL_DATA_PATH = PROCESSED_DATA_DIR / f"val_{SRC_LANG}_{TGT_LANG}.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / f"test_{SRC_LANG}_{TGT_LANG}.csv"
MODEL_SAVE_PATH = str(CHECKPOINT_DIR / "best_model.pt")
LAST_MODEL_SAVE_PATH = str(CHECKPOINT_DIR / "last_model.pt")
VOCAB_SAVE_PATH = str(CHECKPOINT_DIR)
CONFIG_SAVE_PATH = str(CHECKPOINT_DIR / "config.json")
TRAINING_LOG_PATH = str(CHECKPOINT_DIR / "training_log.csv")


def as_dict():
    """Return a JSON-serializable config snapshot."""
    return {
        "DATASETS": DATASETS,
        "DATASET_NAME": DATASET_NAME,
        "DATASET_CONFIG": DATASET_CONFIG,
        "SRC_LANG": SRC_LANG,
        "TGT_LANG": TGT_LANG,
        "LOWERCASE": LOWERCASE,
        "MAX_LENGTH": MAX_LENGTH,
        "MIN_FREQ": MIN_FREQ,
        "TOKENIZER_TYPE": TOKENIZER_TYPE,
        "SENTENCEPIECE_VOCAB_SIZE": SENTENCEPIECE_VOCAB_SIZE,
        "BATCH_SIZE": BATCH_SIZE,
        "EMB_SIZE": EMB_SIZE,
        "NHEAD": NHEAD,
        "FFN_HID_DIM": FFN_HID_DIM,
        "NUM_ENCODER_LAYERS": NUM_ENCODER_LAYERS,
        "NUM_DECODER_LAYERS": NUM_DECODER_LAYERS,
        "DROPOUT": DROPOUT,
        "NUM_EPOCHS": NUM_EPOCHS,
        "LEARNING_RATE": LEARNING_RATE,
        "CLIP_GRAD_NORM": CLIP_GRAD_NORM,
        "MAX_TRAIN_SAMPLES": MAX_TRAIN_SAMPLES,
        "MAX_VAL_SAMPLES": MAX_VAL_SAMPLES,
        "MAX_OPUS_BOOKS_SAMPLES": MAX_OPUS_BOOKS_SAMPLES,
        "MAX_OPUS100_SAMPLES": MAX_OPUS100_SAMPLES,
        "MAX_TOTAL_SAMPLES": MAX_TOTAL_SAMPLES,
        "VALIDATION_RATIO": VALIDATION_RATIO,
        "TEST_RATIO": TEST_RATIO,
        "RANDOM_SEED": RANDOM_SEED,
        "DEVICE": DEVICE,
        "CHECKPOINT_DIR": str(CHECKPOINT_DIR),
        "COMBINED_DATA_PATH": str(COMBINED_DATA_PATH),
        "TRAIN_DATA_PATH": str(TRAIN_DATA_PATH),
        "VAL_DATA_PATH": str(VAL_DATA_PATH),
        "TEST_DATA_PATH": str(TEST_DATA_PATH),
    }
