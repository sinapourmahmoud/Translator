import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from config import get_config, get_weights_file_path, latest_weights_file_path
from dataset import causal_mask
from model import build_transformer


def best_weights_file_path(config):
    """Prefer the averaged checkpoint (see average_checkpoints.py), fall back to the latest epoch."""
    averaged = Path(f"{config['datasource']}_{config['model_folder']}") / "averaged.pt"
    if averaged.exists():
        return str(averaged)
    return latest_weights_file_path(config)


class Translator:
    """Loads the trained transformer once and translates text from lang_src to lang_tar."""

    def __init__(self, config=None, weights: str | None = None, epoch: str | None = None,
                 device: str | torch.device | None = None, beam_size: int = 5, length_penalty: float = 0.6,
                 no_repeat_ngram_size: int = 3, model=None, tokenizer_src=None, tokenizer_tar=None):
        self.config = config or get_config()
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.seq_len = self.config['seq_len']

        self.tokenizer_src = tokenizer_src or Tokenizer.from_file(self.config['tokenizer_file'].format(self.config['lang_src']))
        self.tokenizer_tar = tokenizer_tar or Tokenizer.from_file(self.config['tokenizer_file'].format(self.config['lang_tar']))

        if model is not None:
            # Use an already-loaded model (e.g. for validation during training).
            self.model = model
            self.weights_file = None
        else:
            self.model = build_transformer(
                self.tokenizer_src.get_vocab_size(),
                self.tokenizer_tar.get_vocab_size(),
                self.seq_len,
                self.seq_len,
                self.config['d_model'],
            ).to(self.device)

            if weights is None:
                weights = get_weights_file_path(self.config, epoch) if epoch else best_weights_file_path(self.config)
            if weights is None or not Path(weights).exists():
                raise FileNotFoundError("No trained weights found. Run train.py first.")

            state = torch.load(weights, map_location=self.device)
            self.model.load_state_dict(state['model_state_dict'])
            self.weights_file = weights
        self.model.eval()

        self.sos_id = self.tokenizer_tar.token_to_id('[SOS]')
        self.eos_id = self.tokenizer_tar.token_to_id('[EOS]')
        self.pad_id = self.tokenizer_tar.token_to_id('[PAD]')
        self.unk_id = self.tokenizer_tar.token_to_id('[UNK]')

    # ------------------------------------------------------------------ decoding

    def _step_log_probs(self, encoder_output, encoder_mask, decoder_input):
        n, t = decoder_input.shape
        decoder_mask = causal_mask(t).type_as(encoder_mask).to(self.device)
        out = self.model.decode(encoder_output.expand(n, -1, -1), encoder_mask, decoder_input, decoder_mask)
        return torch.log_softmax(self.model.project(out[:, -1]), dim=-1)

    def _block_repeats(self, log_probs, sequences):
        """Forbid tokens that would repeat an n-gram already in the sequence; also never emit [PAD]/[SOS]."""
        log_probs[:, [self.pad_id, self.sos_id]] = float('-inf')
        n = self.no_repeat_ngram_size
        if n <= 0:
            return log_probs
        for i, seq in enumerate(sequences):
            if len(seq) < n:
                continue
            prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
            for j in range(len(seq) - n + 1):
                if tuple(seq[j:j + n - 1]) == prefix:
                    log_probs[i, seq[j + n - 1]] = float('-inf')
        return log_probs

    @torch.no_grad()
    def greedy_decode(self, encoder_input, encoder_mask) -> list[int]:
        encoder_output = self.model.encode(encoder_input, encoder_mask)
        seq = [self.sos_id]
        while len(seq) < self.seq_len:
            dec = torch.tensor([seq], dtype=torch.int64, device=self.device)
            log_probs = self._block_repeats(self._step_log_probs(encoder_output, encoder_mask, dec), [seq])
            token = int(log_probs.argmax(dim=-1))
            seq.append(token)
            if token == self.eos_id:
                break
        return seq

    @torch.no_grad()
    def beam_search(self, encoder_input, encoder_mask, max_len: int) -> list[int]:
        k = self.beam_size
        encoder_output = self.model.encode(encoder_input, encoder_mask)

        beams = [[self.sos_id]]
        scores = torch.zeros(1, device=self.device)
        finished: list[tuple[float, list[int]]] = []

        def normalized(score: float, length: int) -> float:
            return score / (((5 + length) / 6) ** self.length_penalty)

        for _ in range(max_len):
            dec = torch.tensor(beams, dtype=torch.int64, device=self.device)
            log_probs = self._block_repeats(self._step_log_probs(encoder_output, encoder_mask, dec), beams)

            total = (scores.unsqueeze(1) + log_probs).view(-1)
            top_scores, top_idx = total.topk(2 * k)
            vocab = log_probs.size(1)

            new_beams, new_scores = [], []
            for score, idx in zip(top_scores.tolist(), top_idx.tolist()):
                if score == float('-inf'):
                    break
                beam_i, token = divmod(idx, vocab)
                seq = beams[beam_i] + [token]
                if token == self.eos_id:
                    finished.append((normalized(score, len(seq) - 1), seq))
                else:
                    new_beams.append(seq)
                    new_scores.append(score)
                if len(new_beams) == k:
                    break

            if not new_beams:
                break
            # Stop when the best finished hypothesis can no longer be beaten by any live beam.
            if len(finished) >= k:
                best_finished = max(f[0] for f in finished)
                best_alive = max(normalized(s, len(b)) for s, b in zip(new_scores, new_beams))
                if best_finished >= best_alive:
                    break

            beams = new_beams
            scores = torch.tensor(new_scores, device=self.device)

        if not finished:
            finished = [(normalized(float(s), len(b) - 1), b) for s, b in zip(scores.tolist(), beams)]
        return max(finished, key=lambda f: f[0])[1]

    # ------------------------------------------------------------------ public API

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""

        ids = self.tokenizer_src.encode(text).ids[: self.seq_len - 2]
        # No padding needed for a single sentence; the encoder only sees the real tokens.
        encoder_input = torch.tensor([[self.sos_id] + ids + [self.eos_id]], dtype=torch.int64, device=self.device)
        encoder_mask = torch.ones(1, 1, 1, encoder_input.size(1), dtype=torch.int, device=self.device)

        if self.beam_size > 1:
            max_len = min(self.seq_len - 1, int(len(ids) * 2) + 10)
            out_ids = self.beam_search(encoder_input, encoder_mask, max_len)
        else:
            out_ids = self.greedy_decode(encoder_input, encoder_mask)

        decoded = self.tokenizer_tar.decode(out_ids)  # special tokens are skipped
        # A BPE tokenizer with a Metaspace decoder restores spacing itself; the old WordLevel one needs help.
        return decoded.strip() if self.tokenizer_tar.decoder is not None else _detokenize(decoded)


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
