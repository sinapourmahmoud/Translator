import random

import torch
from torch.utils.data import Dataset, Sampler


class BilingualDataset(Dataset):
    """Pre-tokenized sentence pairs. Padding happens per batch in `collate`, not per sentence."""

    def __init__(self, ds, src_lang, tar_lang):
        super().__init__()
        self.ds = ds
        self.src_lang = src_lang
        self.tar_lang = tar_lang

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        row = self.ds[index]
        return {
            "src_ids": row["src_ids"],
            "tar_ids": row["tar_ids"],
            "src_text": row["translation"][self.src_lang],
            "tar_text": row["translation"][self.tar_lang],
        }


class Collator:
    """Builds padded tensors and attention masks for a batch.

    encoder_input: [SOS] src [EOS] [PAD]...
    decoder_input: [SOS] tar [PAD]...
    label:         tar [EOS] [PAD]...
    """

    def __init__(self, sos_id: int, eos_id: int, src_pad_id: int, tar_pad_id: int):
        self.sos_id = sos_id
        self.eos_id = eos_id
        self.src_pad_id = src_pad_id
        self.tar_pad_id = tar_pad_id

    def __call__(self, batch):
        src_len = max(len(b["src_ids"]) for b in batch) + 2
        tar_len = max(len(b["tar_ids"]) for b in batch) + 1

        encoder_input = torch.full((len(batch), src_len), self.src_pad_id, dtype=torch.int64)
        decoder_input = torch.full((len(batch), tar_len), self.tar_pad_id, dtype=torch.int64)
        label = torch.full((len(batch), tar_len), self.tar_pad_id, dtype=torch.int64)

        for i, b in enumerate(batch):
            src = [self.sos_id] + list(b["src_ids"]) + [self.eos_id]
            tar = list(b["tar_ids"])
            encoder_input[i, :len(src)] = torch.tensor(src)
            decoder_input[i, :len(tar) + 1] = torch.tensor([self.sos_id] + tar)
            label[i, :len(tar) + 1] = torch.tensor(tar + [self.eos_id])

        encoder_mask = (encoder_input != self.src_pad_id).unsqueeze(1).unsqueeze(1).int()        # (B, 1, 1, S)
        decoder_mask = (decoder_input != self.tar_pad_id).unsqueeze(1).unsqueeze(1).int() \
            & causal_mask(tar_len).unsqueeze(0).int()                                           # (B, 1, T, T)

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "src_text": [b["src_text"] for b in batch],
            "tar_text": [b["tar_text"] for b in batch],
        }


class TokenBatchSampler(Sampler):
    """Groups sentences of similar length so each batch holds about `max_tokens` tokens.

    Much less padding than fixed-size batches, so far more real tokens per GPU step.
    """

    def __init__(self, lengths: list[int], max_tokens: int, shuffle: bool = True, seed: int = 0):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._batches = self._build_batches()

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self._batches = self._build_batches()

    def _build_batches(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)

        # Sort inside large chunks: similar lengths end up together, while keeping randomness across chunks.
        chunk = self.max_tokens * 50
        batches = []
        for start in range(0, len(indices), chunk):
            part = sorted(indices[start:start + chunk], key=lambda i: self.lengths[i])
            batch, longest = [], 0
            for i in part:
                longest_if_added = max(longest, self.lengths[i])
                if batch and longest_if_added * (len(batch) + 1) > self.max_tokens:
                    batches.append(batch)
                    batch, longest_if_added = [], self.lengths[i]
                batch.append(i)
                longest = longest_if_added
            if batch:
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0
