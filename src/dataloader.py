import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.tokenizer_utils import tokenize


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]
        src_indices = self.src_vocab.encode_text(
            src_text,
            tokenizer=tokenize,
            add_sos=False,
            add_eos=True,
        )
        tgt_indices = self.tgt_vocab.encode_text(
            tgt_text,
            tokenizer=tokenize,
            add_sos=True,
            add_eos=True,
        )

        return (
            torch.tensor(src_indices, dtype=torch.long),
            torch.tensor(tgt_indices, dtype=torch.long),
        )


def make_collate_fn(src_pad_idx, tgt_pad_idx):
    def collate_fn(batch):
        src_batch, tgt_batch = zip(*batch)
        src_batch = pad_sequence(src_batch, batch_first=True, padding_value=src_pad_idx)
        tgt_batch = pad_sequence(tgt_batch, batch_first=True, padding_value=tgt_pad_idx)

        tgt_input = tgt_batch[:, :-1]
        tgt_output = tgt_batch[:, 1:]
        return src_batch, tgt_input, tgt_output

    return collate_fn


def create_dataloader(dataset, batch_size, src_pad_idx, tgt_pad_idx, shuffle=False, num_workers=0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_collate_fn(src_pad_idx, tgt_pad_idx),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
