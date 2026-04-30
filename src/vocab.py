import json
from collections import Counter
from pathlib import Path

import sentencepiece as spm


PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


class Vocabulary:
    def __init__(self, word2idx=None):
        if word2idx is None:
            word2idx = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
        self.word2idx = dict(word2idx)
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

    def __len__(self):
        return len(self.word2idx)

    @property
    def pad_idx(self):
        return self.word2idx[PAD_TOKEN]

    @property
    def sos_idx(self):
        return self.word2idx[SOS_TOKEN]

    @property
    def eos_idx(self):
        return self.word2idx[EOS_TOKEN]

    @property
    def unk_idx(self):
        return self.word2idx[UNK_TOKEN]

    def token_to_idx(self, token):
        return self.word2idx.get(token, self.unk_idx)

    def numericalize(self, tokens, add_sos=False, add_eos=True):
        indices = []
        if add_sos:
            indices.append(self.sos_idx)
        indices.extend(self.token_to_idx(token) for token in tokens)
        if add_eos:
            indices.append(self.eos_idx)
        return indices

    def decode_indices(self, indices, remove_special=True):
        words = []
        for index in indices:
            word = self.idx2word.get(int(index), UNK_TOKEN)
            if remove_special and word in SPECIAL_TOKENS:
                continue
            words.append(word)
        return " ".join(words)

    def encode_text(self, text, tokenizer, add_sos=False, add_eos=True):
        return self.numericalize(tokenizer(text), add_sos=add_sos, add_eos=add_eos)

    def to_dict(self):
        return {"tokenizer_type": "word", "word2idx": self.word2idx}

    @classmethod
    def from_dict(cls, data):
        return cls(word2idx=data["word2idx"])


class SentencePieceVocabulary:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.processor = spm.SentencePieceProcessor(model_file=str(self.model_path))

    def __len__(self):
        return self.processor.get_piece_size()

    @property
    def pad_idx(self):
        return self.processor.pad_id()

    @property
    def sos_idx(self):
        return self.processor.bos_id()

    @property
    def eos_idx(self):
        return self.processor.eos_id()

    @property
    def unk_idx(self):
        return self.processor.unk_id()

    def encode_text(self, text, tokenizer=None, add_sos=False, add_eos=True):
        indices = []
        if add_sos:
            indices.append(self.sos_idx)
        indices.extend(self.processor.encode(str(text), out_type=int))
        if add_eos:
            indices.append(self.eos_idx)
        return indices

    def decode_indices(self, indices, remove_special=True):
        ids = [int(index) for index in indices]
        if remove_special:
            special_ids = {self.pad_idx, self.sos_idx, self.eos_idx, self.unk_idx}
            ids = [index for index in ids if index not in special_ids]
        return self.processor.decode(ids)

    def to_dict(self):
        return {
            "tokenizer_type": "sentencepiece",
            "model_file": self.model_path.name,
            "vocab_size": len(self),
        }


def build_vocab(tokenized_texts, min_freq=2):
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)

    vocab = Vocabulary()
    for token, freq in counter.items():
        if freq >= min_freq and token not in vocab.word2idx:
            idx = len(vocab.word2idx)
            vocab.word2idx[token] = idx
            vocab.idx2word[idx] = token
    return vocab


def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab.to_dict(), f, ensure_ascii=False, indent=2)


def load_vocab(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("tokenizer_type") == "sentencepiece":
        return SentencePieceVocabulary(path.parent / data["model_file"])
    return Vocabulary.from_dict(data)
