import math
from pathlib import Path

import torch
from torch import nn

import config
from prepare_data import prepare_data
from src.dataloader import TranslationDataset, create_dataloader
from src.model import Seq2SeqTransformer
from src.save_utils import append_training_log, save_checkpoint, save_training_assets
from src.train_utils import evaluate_loss, train_one_epoch


def build_model(src_vocab, tgt_vocab, device):
    model = Seq2SeqTransformer(
        num_encoder_layers=config.NUM_ENCODER_LAYERS,
        num_decoder_layers=config.NUM_DECODER_LAYERS,
        emb_size=config.EMB_SIZE,
        nhead=config.NHEAD,
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        dim_feedforward=config.FFN_HID_DIM,
        dropout=config.DROPOUT,
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
    )

    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)

    return model.to(device)


def main():
    device = torch.device(config.DEVICE)
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA is not available. Training on CPU will be slow.")

    checkpoint_dir = Path(config.CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and preparing OPUS Books + OPUS-100...")
    train_pairs, val_pairs, src_vocab, tgt_vocab = prepare_data()
    print(f"Direction: {config.SRC_LANG} -> {config.TGT_LANG}")
    print(f"Combined data: {config.COMBINED_DATA_PATH}")
    print(f"Checkpoints: {config.CHECKPOINT_DIR}")
    print(f"Train pairs: {len(train_pairs)} | Validation pairs: {len(val_pairs)}")
    print(f"Source vocab: {len(src_vocab)} | Target vocab: {len(tgt_vocab)}")

    train_dataset = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    val_dataset = TranslationDataset(val_pairs, src_vocab, tgt_vocab)

    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
        shuffle=True,
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
        shuffle=False,
    )

    model = build_model(src_vocab, tgt_vocab, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_idx)

    config_snapshot = config.as_dict()
    save_training_assets(checkpoint_dir, config_snapshot, src_vocab, tgt_vocab)

    best_val_loss = math.inf
    for epoch in range(1, config.NUM_EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            pad_indices=(src_vocab.pad_idx, tgt_vocab.pad_idx),
            device=device,
            clip_grad_norm=config.CLIP_GRAD_NORM,
        )
        val_loss = evaluate_loss(
            model,
            val_loader,
            loss_fn,
            pad_indices=(src_vocab.pad_idx, tgt_vocab.pad_idx),
            device=device,
        )

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            save_checkpoint(
                config.MODEL_SAVE_PATH,
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
                config_snapshot,
                src_vocab,
                tgt_vocab,
            )

        save_checkpoint(
            config.LAST_MODEL_SAVE_PATH,
            model,
            optimizer,
            epoch,
            train_loss,
            val_loss,
            config_snapshot,
            src_vocab,
            tgt_vocab,
        )
        append_training_log(
            config.TRAINING_LOG_PATH,
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "is_best": int(is_best),
            },
        )

        print(
            f"Epoch {epoch:02d}/{config.NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | best={best_val_loss:.4f}"
        )

    print(f"Training finished. Best model saved at: {config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
