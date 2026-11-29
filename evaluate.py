"""Score the trained model with BLEU on the held-out opus-100 test split (never seen in training).

Usage:  python evaluate.py [num_samples]          # default 500
"""
import os
import sys
import time

for _var in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_var, "").startswith("socks://"):
        os.environ.pop(_var)

from datasets import load_dataset
from torchmetrics.text import SacreBLEUScore

from config import get_config, latest_weights_file_path
from translate import Translator, best_weights_file_path

EXAMPLES = [
    "Where are you going?",
    "I don't know what to say.",
    "The old man opened the door and went out into the garden.",
    "My sister is a doctor and she lives in Rome.",
    "We will meet tomorrow morning at the station.",
    "Can you help me find my keys?",
    "It was raining all night, so we stayed at home.",
    "I need to charge my phone before we leave.",
]


def evaluate(translator: Translator, pairs, label: str):
    start = time.time()
    preds = [translator.translate(src) for src, _ in pairs]
    score = SacreBLEUScore()(preds, [[ref] for _, ref in pairs]).item() * 100
    print(f"{label:<45} BLEU {score:5.2f}   ({time.time() - start:.0f}s)")


if __name__ == '__main__':
    config = get_config()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500

    test = load_dataset(config['dataset'], f"{config['lang_src']}-{config['lang_tar']}", split='test')
    pairs = [(t[config['lang_src']], t[config['lang_tar']]) for t in test['translation'][:n]]

    latest = latest_weights_file_path(config)
    best = best_weights_file_path(config)
    setups = [(f"{latest}, greedy", dict(weights=latest, beam_size=1)),
              (f"{latest}, beam 5", dict(weights=latest, beam_size=5))]
    if best != latest:
        setups.append((f"{best}, beam 5", dict(weights=best, beam_size=5)))

    translator = None
    for label, kwargs in setups:
        translator = Translator(config, **kwargs)
        evaluate(translator, pairs, label)

    print("\nExamples (last setup):")
    for s in EXAMPLES:
        print(f"  EN  {s}\n  IT  {translator.translate(s)}\n")
