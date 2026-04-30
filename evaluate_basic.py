from pathlib import Path

import torch

import config
from src.model import Seq2SeqTransformer, create_mask, generate_square_subsequent_mask
from src.tokenizer_utils import normalize_text, tokenize
from src.vocab import load_vocab


def load_trained_model(checkpoint_path, src_vocab, tgt_vocab, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint["config"]

    model = Seq2SeqTransformer(
        num_encoder_layers=model_config["NUM_ENCODER_LAYERS"],
        num_decoder_layers=model_config["NUM_DECODER_LAYERS"],
        emb_size=model_config["EMB_SIZE"],
        nhead=model_config["NHEAD"],
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        dim_feedforward=model_config["FFN_HID_DIM"],
        dropout=model_config["DROPOUT"],
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def greedy_translate(model, sentence, src_vocab, tgt_vocab, device, max_length=40):
    sentence = normalize_text(sentence, lowercase=config.LOWERCASE)
    src_indices = src_vocab.encode_text(sentence, tokenizer=tokenize, add_sos=False, add_eos=True)
    src = torch.tensor(src_indices, dtype=torch.long, device=device).unsqueeze(0)

    src_mask, _, src_padding_mask, _ = create_mask(
        src,
        torch.ones((1, 1), dtype=torch.long, device=device),
        src_vocab.pad_idx,
        tgt_vocab.pad_idx,
        device,
    )
    memory = model.encode(src, src_mask=src_mask, src_padding_mask=src_padding_mask)

    generated = torch.tensor([[tgt_vocab.sos_idx]], dtype=torch.long, device=device)
    for _ in range(max_length):
        tgt_mask = generate_square_subsequent_mask(generated.size(1), device)
        decoded = model.decode(
            generated,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        logits = model.generator(decoded[:, -1, :])
        next_token = int(logits.argmax(dim=-1).item())
        generated = torch.cat(
            [generated, torch.tensor([[next_token]], dtype=torch.long, device=device)],
            dim=1,
        )
        if next_token == tgt_vocab.eos_idx:
            break

    return tgt_vocab.decode_indices(generated.squeeze(0).tolist(), remove_special=True)


@torch.no_grad()
def beam_search_translate(
    model,
    sentence,
    src_vocab,
    tgt_vocab,
    device,
    max_length=40,
    beam_size=10,
    length_penalty=0.7,
):
    sentence = normalize_text(sentence, lowercase=config.LOWERCASE)
    src_indices = src_vocab.encode_text(sentence, tokenizer=tokenize, add_sos=False, add_eos=True)
    src = torch.tensor(src_indices, dtype=torch.long, device=device).unsqueeze(0)

    src_mask, _, src_padding_mask, _ = create_mask(
        src,
        torch.ones((1, 1), dtype=torch.long, device=device),
        src_vocab.pad_idx,
        tgt_vocab.pad_idx,
        device,
    )
    memory = model.encode(src, src_mask=src_mask, src_padding_mask=src_padding_mask)

    beams = [([tgt_vocab.sos_idx], 0.0)]
    finished = []

    for _ in range(max_length):
        candidates = []
        for token_ids, score in beams:
            if token_ids[-1] == tgt_vocab.eos_idx:
                finished.append((token_ids, score))
                continue

            generated = torch.tensor([token_ids], dtype=torch.long, device=device)
            tgt_mask = generate_square_subsequent_mask(generated.size(1), device)
            decoded = model.decode(
                generated,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_padding_mask,
            )
            logits = model.generator(decoded[:, -1, :])
            log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
            top_scores, top_indices = torch.topk(log_probs, beam_size)

            for next_score, next_token in zip(top_scores.tolist(), top_indices.tolist()):
                candidates.append((token_ids + [int(next_token)], score + float(next_score)))

        if not candidates:
            break

        beams = sorted(candidates, key=lambda item: normalized_score(item, length_penalty), reverse=True)[
            :beam_size
        ]

    finished.extend(beams)
    best_tokens, _ = max(finished, key=lambda item: normalized_score(item, length_penalty))
    return tgt_vocab.decode_indices(best_tokens, remove_special=True)


def normalized_score(candidate, length_penalty):
    token_ids, score = candidate
    length = max(1, len(token_ids) - 1)
    return score / (length ** length_penalty)


def main():
    device = torch.device(config.DEVICE)
    checkpoint_dir = Path(config.CHECKPOINT_DIR)
    checkpoint_path = checkpoint_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run python train.py first.")

    src_vocab = load_vocab(checkpoint_dir / "src_vocab.json")
    tgt_vocab = load_vocab(checkpoint_dir / "tgt_vocab.json")
    model = load_trained_model(checkpoint_path, src_vocab, tgt_vocab, device)

    test_sentences = [
    "I like books.",
    "I read books.",
    "I love books.",
    ]


    print("Beam search decoding check. Quality may be limited when training from scratch.")
    for sentence in test_sentences:
        translation = beam_search_translate(
            model,
            sentence,
            src_vocab,
            tgt_vocab,
            device,
            max_length=config.MAX_LENGTH,
            beam_size=5,
        )
        print(f"{config.SRC_LANG}: {sentence}")
        print(f"{config.TGT_LANG}: {translation}")
        print("-" * 40)


if __name__ == "__main__":
    main()
