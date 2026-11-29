"""Average the model weights of the last N epoch checkpoints into one file.

Averaging the final checkpoints smooths out the noise of individual epochs and
usually gives a small but free quality boost (Vaswani et al. 2017 averaged the
last 5 checkpoints for their base model).

Usage:  python average_checkpoints.py            # last 5 epochs
        python average_checkpoints.py 15 16 17   # specific epochs
"""
import sys
from pathlib import Path

import torch

from config import get_config, get_weights_file_path


def average_checkpoints(config, epochs: list[str]) -> str:
    avg_state = None
    for epoch in epochs:
        path = get_weights_file_path(config, epoch)
        print(f"Loading {path}")
        state = torch.load(path, map_location='cpu')['model_state_dict']
        if avg_state is None:
            avg_state = {k: v.clone().double() for k, v in state.items()}
        else:
            for k, v in state.items():
                avg_state[k] += v.double()
        del state

    for k, v in avg_state.items():
        avg_state[k] = (v / len(epochs)).float()

    # Not named tmodel_* so train.py's "latest" preload never picks it up.
    out = Path(f"{config['datasource']}_{config['model_folder']}") / "averaged.pt"
    torch.save({'model_state_dict': avg_state, 'epochs': epochs}, out)
    print(f"Saved {out}")
    return str(out)


if __name__ == '__main__':
    config = get_config()
    if len(sys.argv) > 1:
        epochs = [f"{int(e):02d}" for e in sys.argv[1:]]
    else:
        folder = Path(f"{config['datasource']}_{config['model_folder']}")
        all_epochs = sorted(int(p.stem.removeprefix(config['model_basename']))
                            for p in folder.glob(f"{config['model_basename']}*.pt"))
        epochs = [f"{e:02d}" for e in all_epochs[-5:]]
    average_checkpoints(config, epochs)
