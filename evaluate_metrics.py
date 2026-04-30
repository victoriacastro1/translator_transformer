import argparse
from pathlib import Path

import sacrebleu
import torch
from rouge_score import rouge_scorer
from tqdm import tqdm

import config
from evaluate_basic import beam_search_translate, greedy_translate, load_trained_model
from prepare_data import read_pairs_csv
from src.dataset_utils import limit_samples
from src.tokenizer_utils import normalize_text, tokenize
from src.vocab import load_vocab


def load_validation_pairs(max_samples):
    val_path = Path(config.VAL_DATA_PATH)
    if not val_path.exists():
        raise FileNotFoundError(f"Validation split not found: {val_path}. Run python prepare_data.py first.")
    val_pairs = read_pairs_csv(val_path)
    return limit_samples(val_pairs, max_samples)


def translate_sentence(model, sentence, src_vocab, tgt_vocab, device, decoding, beam_size):
    if decoding == "beam":
        return beam_search_translate(
            model,
            sentence,
            src_vocab,
            tgt_vocab,
            device,
            max_length=config.MAX_LENGTH,
            beam_size=beam_size,
        )
    return greedy_translate(
        model,
        sentence,
        src_vocab,
        tgt_vocab,
        device,
        max_length=config.MAX_LENGTH,
    )


def compute_rouge_scores(predictions, references):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    if not predictions:
        return totals

    for prediction, reference in zip(predictions, references):
        scores = scorer.score(reference, prediction)
        for metric_name in totals:
            totals[metric_name] += scores[metric_name].fmeasure

    return {metric_name: score / len(predictions) for metric_name, score in totals.items()}


def compute_exact_match(predictions, references):
    if not predictions:
        return 0.0
    matches = 0
    for prediction, reference in zip(predictions, references):
        normalized_prediction = normalize_text(prediction, lowercase=config.LOWERCASE)
        normalized_reference = normalize_text(reference, lowercase=config.LOWERCASE)
        matches += int(normalized_prediction == normalized_reference)
    return matches / len(predictions)


def compute_token_accuracy(predictions, references):
    correct_tokens = 0
    total_tokens = 0
    for prediction, reference in zip(predictions, references):
        prediction_tokens = tokenize(normalize_text(prediction, lowercase=config.LOWERCASE))
        reference_tokens = tokenize(normalize_text(reference, lowercase=config.LOWERCASE))
        total_tokens += len(reference_tokens)
        correct_tokens += sum(
            int(pred_token == ref_token)
            for pred_token, ref_token in zip(prediction_tokens, reference_tokens)
        )
    if total_tokens == 0:
        return 0.0
    return correct_tokens / total_tokens


def main():
    parser = argparse.ArgumentParser(description="Evaluate translation metrics on validation data.")
    parser.add_argument("--max-samples", type=int, default=200, help="0 means use all validation pairs.")
    parser.add_argument("--decoding", choices=["beam", "greedy"], default="beam")
    parser.add_argument("--beam-size", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(config.DEVICE)
    checkpoint_dir = Path(config.CHECKPOINT_DIR)
    checkpoint_path = checkpoint_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run python train.py first.")

    src_vocab = load_vocab(checkpoint_dir / "src_vocab.json")
    tgt_vocab = load_vocab(checkpoint_dir / "tgt_vocab.json")
    model = load_trained_model(checkpoint_path, src_vocab, tgt_vocab, device)

    max_samples = None if args.max_samples == 0 else args.max_samples
    val_pairs = load_validation_pairs(max_samples)

    predictions = []
    references = []
    for src_text, tgt_text in tqdm(val_pairs, desc="Translating validation samples"):
        prediction = translate_sentence(
            model,
            src_text,
            src_vocab,
            tgt_vocab,
            device,
            decoding=args.decoding,
            beam_size=args.beam_size,
        )
        predictions.append(prediction)
        references.append(tgt_text)

    bleu = sacrebleu.corpus_bleu(predictions, [references])
    chrf = sacrebleu.corpus_chrf(predictions, [references])
    rouge_scores = compute_rouge_scores(predictions, references)
    exact_match = compute_exact_match(predictions, references)
    token_accuracy = compute_token_accuracy(predictions, references)

    print(f"Validation samples: {len(val_pairs)}")
    print(f"Decoding: {args.decoding}")
    if args.decoding == "beam":
        print(f"Beam size: {args.beam_size}")
    print(f"BLEU: {bleu.score:.2f}")
    print(f"chrF: {chrf.score:.2f}")
    print(f"ROUGE-1 F1: {rouge_scores['rouge1'] * 100:.2f}")
    print(f"ROUGE-2 F1: {rouge_scores['rouge2'] * 100:.2f}")
    print(f"ROUGE-L F1: {rouge_scores['rougeL'] * 100:.2f}")
    print(f"Exact match: {exact_match * 100:.2f}%")
    print(f"Token accuracy: {token_accuracy * 100:.2f}%")
    print()
    print("Examples:")
    for index, ((src_text, tgt_text), prediction) in enumerate(zip(val_pairs[:5], predictions[:5]), start=1):
        print(f"{index}. {config.SRC_LANG}: {src_text}")
        print(f"   ref: {tgt_text}")
        print(f"   pred: {prediction}")


if __name__ == "__main__":
    main()
