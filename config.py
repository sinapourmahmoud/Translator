from pathlib import Path

def get_config():
    return {
        # data
        "dataset": "Helsinki-NLP/opus-100",   # 1M modern en-it pairs with real validation/test splits
        "datasource": "opus100",              # short name used for folders / file names
        "lang_src": "en",
        "lang_tar": "it",
        "seq_len": 128,                       # max tokens per sentence (incl. [SOS]/[EOS]); longer pairs are dropped
        "vocab_size": 16000,                  # BPE vocabulary size per language
        "tokenizer_file": "tokenizer_opus100_{0}.json",

        # training
        "max_tokens": 3000,                   # tokens per batch (batches are built by length, not by sentence count)
        "grad_accum_steps": 2,                # sum gradients of 2 batches per update -> ~6000 tokens per update
        "num_epochs": 20,
        "lr": 5e-4,                           # peak learning rate, reached after warmup
        "warmup_steps": 4000,
        "label_smoothing": 0.1,
        "grad_clip": 1.0,
        "num_workers": 4,
        "val_bleu_samples": 500,              # validation sentences translated for BLEU after each epoch

        # model
        "d_model": 512,

        # checkpoints / logs
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": "latest",
        "experiment_name": "runs/opus100",
    }

def get_weights_file_path(config, epoch: str):
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)


def latest_weights_file_path(config):
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    model_filename = f"{config['model_basename']}*"
    weights_files = list(Path(model_folder).glob(model_filename))
    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])
