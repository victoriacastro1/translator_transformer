import torch
from tqdm.auto import tqdm

from src.model import create_mask


def train_one_epoch(model, dataloader, optimizer, loss_fn, pad_indices, device, clip_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    src_pad_idx, tgt_pad_idx = pad_indices

    progress = tqdm(dataloader, desc="Training", leave=False)
    for src, tgt_input, tgt_output in progress:
        src = src.to(device)
        tgt_input = tgt_input.to(device)
        tgt_output = tgt_output.to(device)

        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input, src_pad_idx, tgt_pad_idx, device
        )

        logits = model(
            src,
            tgt_input,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )

        loss = loss_fn(logits.reshape(-1, logits.shape[-1]), tgt_output.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(1, len(dataloader))


@torch.no_grad()
def evaluate_loss(model, dataloader, loss_fn, pad_indices, device):
    model.eval()
    total_loss = 0.0
    src_pad_idx, tgt_pad_idx = pad_indices

    for src, tgt_input, tgt_output in tqdm(dataloader, desc="Validation", leave=False):
        src = src.to(device)
        tgt_input = tgt_input.to(device)
        tgt_output = tgt_output.to(device)

        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input, src_pad_idx, tgt_pad_idx, device
        )

        logits = model(
            src,
            tgt_input,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        loss = loss_fn(logits.reshape(-1, logits.shape[-1]), tgt_output.reshape(-1))
        total_loss += loss.item()

    return total_loss / max(1, len(dataloader))
