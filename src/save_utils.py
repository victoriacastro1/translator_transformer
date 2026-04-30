import csv
import json
from pathlib import Path

import torch

from src.vocab import save_vocab


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_checkpoint(path, model, optimizer, epoch, train_loss, val_loss, config, src_vocab, tgt_vocab):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "config": config,
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
    }
    torch.save(checkpoint, path)


def save_training_assets(checkpoint_dir, config, src_vocab, tgt_vocab):
    ensure_dir(checkpoint_dir)
    save_vocab(src_vocab, Path(checkpoint_dir) / "src_vocab.json")
    save_vocab(tgt_vocab, Path(checkpoint_dir) / "tgt_vocab.json")
    save_json(config, Path(checkpoint_dir) / "config.json")


def append_training_log(log_path, row):
    path = Path(log_path)
    is_new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "is_best"])
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)
