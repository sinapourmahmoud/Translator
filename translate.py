import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from config import get_config, get_weights_file_path, latest_weights_file_path
from dataset import causal_mask
from model import build_transformer


class Translator:
    """Loads the trained transformer once and translates text from lang_src to lang_tar."""

    def __init__(self, config=None, epoch: str | None = None, device: str | None = None):
        self.config = config or get_config()
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        self.tokenizer_src = Tokenizer.from_file(self.config['tokenizer_file'].format(self.config['lang_src']))
        self.tokenizer_tar = Tokenizer.from_file(self.config['tokenizer_file'].format(self.config['lang_tar']))

        self.seq_len = self.config['seq_len']
        self.model = build_transformer(
            self.tokenizer_src.get_vocab_size(),
            self.tokenizer_tar.get_vocab_size(),
            self.seq_len,
            self.seq_len,
            self.config['d_model'],
        ).to(self.device)

        weights = get_weights_file_path(self.config, epoch) if epoch else latest_weights_file_path(self.config)
        if weights is None or not Path(weights).exists():
            raise FileNotFoundError("No trained weights found. Run train.py first.")

        state = torch.load(weights, map_location=self.device)
        self.model.load_state_dict(state['model_state_dict'])
        self.model.eval()
        self.weights_file = weights

        self.sos_id = self.tokenizer_tar.token_to_id('[SOS]')
        self.eos_id = self.tokenizer_tar.token_to_id('[EOS]')
        self.pad_id = self.tokenizer_tar.token_to_id('[PAD]')

    @torch.no_grad()
    def greedy_decode(self, encoder_input: torch.Tensor, encoder_mask: torch.Tensor) -> list[int]:
        encoder_output = self.model.encode(encoder_input, encoder_mask)

        decoder_input = torch.tensor([[self.sos_id]], dtype=torch.int64, device=self.device)

        while decoder_input.size(1) < self.seq_len:
            decoder_mask = causal_mask(decoder_input.size(1)).type_as(encoder_mask).to(self.device)
            out = self.model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            logits = self.model.project(out[:, -1])
            next_token = logits.argmax(dim=-1)

            decoder_input = torch.cat([decoder_input, next_token.unsqueeze(0)], dim=1)
            if next_token.item() == self.eos_id:
                break

        return decoder_input.squeeze(0).tolist()

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""

        ids = self.tokenizer_src.encode(text).ids
        max_tokens = self.seq_len - 2
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]

        num_padding = self.seq_len - len(ids) - 2
        encoder_input = torch.tensor(
            [self.sos_id] + ids + [self.eos_id] + [self.pad_id] * num_padding,
            dtype=torch.int64,
            device=self.device,
        ).unsqueeze(0)
        encoder_mask = (encoder_input != self.pad_id).unsqueeze(0).unsqueeze(0).int()

        out_ids = self.greedy_decode(encoder_input, encoder_mask)
        decoded = self.tokenizer_tar.decode(out_ids)  # special tokens are skipped
        return _detokenize(decoded)


def _detokenize(text: str) -> str:
    """The WordLevel tokenizer joins every token with a space; tidy up punctuation spacing."""
    text = re.sub(r"\s+([.,;:!?»)\]])", r"\1", text)
    text = re.sub(r"([«(\[])\s+", r"\1", text)
    text = re.sub(r"(\w)\s*'\s*(\w)", r"\1'\2", text)
    return text.strip()


if __name__ == '__main__':
    translator = Translator()
    print(f"Loaded {translator.weights_file} on {translator.device}")

    if len(sys.argv) > 1:
        print(translator.translate(" ".join(sys.argv[1:])))
    else:
        try:
            while True:
                sentence = input("EN> ")
                print("IT>", translator.translate(sentence))
        except (EOFError, KeyboardInterrupt):
            pass
