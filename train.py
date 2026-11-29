import math
import os
import warnings
from pathlib import Path

# A socks:// ALL_PROXY breaks the Hugging Face HTTP client; the http(s) proxy variables are enough.
for _var in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_var, "").startswith("socks://"):
        os.environ.pop(_var)

# Variable-length batches fragment GPU memory; expandable segments avoid out-of-memory errors from that.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.text import SacreBLEUScore
from tqdm import tqdm

# Huggingface datasets and tokenizers
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from config import get_config, get_weights_file_path, latest_weights_file_path
from dataset import BilingualDataset, Collator, TokenBatchSampler
from model import build_transformer

SPECIAL_TOKENS = ['[UNK]', '[PAD]', '[SOS]', '[EOS]']


def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]


def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))

    if not tokenizer_path.exists():
        # Subword BPE: rare/unseen words are split into known pieces instead of becoming [UNK].
        tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
        tokenizer.normalizer = normalizers.NFKC()
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
        tokenizer.decoder = decoders.Metaspace()   # decode() restores the original spacing
        trainer = BpeTrainer(vocab_size=config['vocab_size'], special_tokens=SPECIAL_TOKENS, min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer, length=len(ds))
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer


def is_clean_pair(item, src_lang, tar_lang):
    """Drop empty and untranslated (copied) pairs."""
    src = item['translation'][src_lang].strip()
    tar = item['translation'][tar_lang].strip()
    return bool(src) and bool(tar) and src.lower() != tar.lower()


def encode_split(ds, tokenizer_src, tokenizer_tar, config, filter_noise: bool):
    src_lang, tar_lang = config['lang_src'], config['lang_tar']
    seq_len = config['seq_len']

    if filter_noise:
        ds = ds.filter(is_clean_pair, fn_kwargs={'src_lang': src_lang, 'tar_lang': tar_lang},
                       desc="Removing empty/untranslated pairs")

    def encode(batch):
        src = tokenizer_src.encode_batch([t[src_lang] for t in batch['translation']])
        tar = tokenizer_tar.encode_batch([t[tar_lang] for t in batch['translation']])
        src_ids = [e.ids for e in src]
        tar_ids = [e.ids for e in tar]
        return {
            'src_ids': src_ids,
            'tar_ids': tar_ids,
            'length': [max(len(s) + 2, len(t) + 1) for s, t in zip(src_ids, tar_ids)],
        }

    ds = ds.map(encode, batched=True, batch_size=2000, desc="Tokenizing")

    def keep(row):
        s, t = len(row['src_ids']), len(row['tar_ids'])
        if s == 0 or t == 0 or s + 2 > seq_len or t + 1 > seq_len:
            return False
        if filter_noise and max(s, t) > 2 * min(s, t) + 5:   # badly aligned pair
            return False
        return True

    return ds.filter(keep, desc="Filtering by length")


def get_ds(config):
    src_lang, tar_lang = config['lang_src'], config['lang_tar']
    ds_raw = load_dataset(config['dataset'], f"{src_lang}-{tar_lang}")

    tokenizer_src = get_or_build_tokenizer(config, ds_raw['train'], src_lang)
    tokenizer_tar = get_or_build_tokenizer(config, ds_raw['train'], tar_lang)

    train_tok = encode_split(ds_raw['train'], tokenizer_src, tokenizer_tar, config, filter_noise=True)
    val_tok = encode_split(ds_raw['validation'], tokenizer_src, tokenizer_tar, config, filter_noise=False)
    print(f"train pairs: {len(ds_raw['train'])} -> {len(train_tok)} after filtering, val pairs: {len(val_tok)}")

    train_ds = BilingualDataset(train_tok, src_lang, tar_lang)
    val_ds = BilingualDataset(val_tok, src_lang, tar_lang)

    collate = Collator(
        sos_id=tokenizer_tar.token_to_id('[SOS]'),
        eos_id=tokenizer_tar.token_to_id('[EOS]'),
        src_pad_id=tokenizer_src.token_to_id('[PAD]'),
        tar_pad_id=tokenizer_tar.token_to_id('[PAD]'),
    )

    # ds['col'] is a lazy Column in datasets>=4; materialize once, the sampler indexes it millions of times.
    train_sampler = TokenBatchSampler(list(train_tok['length']), config['max_tokens'], shuffle=True)
    val_sampler = TokenBatchSampler(list(val_tok['length']), config['max_tokens'], shuffle=False)

    train_data_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate,
                                   num_workers=config['num_workers'], pin_memory=True,
                                   persistent_workers=config['num_workers'] > 0)
    val_data_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate)

    return train_data_loader, val_data_loader, val_ds, tokenizer_src, tokenizer_tar


def get_model(config, vocab_src_len, vocab_tar_len):
    model = build_transformer(vocab_src_len, vocab_tar_len, config["seq_len"], config["seq_len"], config["d_model"])
    return model


def lr_lambda(config):
    """Linear warmup, then inverse square-root decay (the schedule from "Attention Is All You Need")."""
    warmup = config['warmup_steps']

    def f(step):
        step = max(step, 1)
        return min(step / warmup, math.sqrt(warmup / step))
    return f


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


@torch.no_grad()
def run_validation(model, val_data_loader, val_ds, tokenizer_src, tokenizer_tar, loss_fn, config, device,
                   writer, global_step, print_examples: int = 3):
    from translate import Translator  # local import: translate.py imports from this project too

    model.eval()

    # 1. validation loss (teacher forcing, same as training)
    total_loss, total_batches = 0.0, 0
    for batch in val_data_loader:
        with autocast(device):
            encoder_output = model.encode(batch['encoder_input'].to(device), batch['encoder_mask'].to(device))
            decoder_output = model.decode(encoder_output, batch['encoder_mask'].to(device),
                                          batch['decoder_input'].to(device), batch['decoder_mask'].to(device))
            logits = model.project(decoder_output)
        loss = loss_fn(logits.float().view(-1, tokenizer_tar.get_vocab_size()), batch['label'].to(device).view(-1))
        total_loss += loss.item()
        total_batches += 1
    val_loss = total_loss / max(total_batches, 1)

    # 2. BLEU on real (greedy) translations
    translator = Translator(config, model=model, tokenizer_src=tokenizer_src, tokenizer_tar=tokenizer_tar,
                            device=device, beam_size=1)
    n = min(config['val_bleu_samples'], len(val_ds))
    sources, references, predictions = [], [], []
    for i in tqdm(range(n), desc="Validation BLEU", leave=False):
        item = val_ds[i]
        sources.append(item['src_text'])
        references.append(item['tar_text'])
        with autocast(device):
            predictions.append(translator.translate(item['src_text']))
    bleu = SacreBLEUScore()(predictions, [[r] for r in references]).item() * 100

    print(f"\nval loss {val_loss:.3f} | val BLEU {bleu:.2f}")
    for src, ref, pred in list(zip(sources, references, predictions))[:print_examples]:
        print(f"  SOURCE    {src}\n  TARGET    {ref}\n  PREDICTED {pred}\n")

    writer.add_scalar('val loss', val_loss, global_step)
    writer.add_scalar('val BLEU', bleu, global_step)
    writer.flush()
    model.train()
    return val_loss, bleu


def train_model(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device is run on {device}")
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)
    train_data_loader, val_data_loader, val_ds, tokenizer_src, tokenizer_tar = get_ds(config)

    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tar.get_vocab_size()).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    writer = SummaryWriter(config['experiment_name'])

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], betas=(0.9, 0.98), eps=1e-9)
    scheduler = LambdaLR(optimizer, lr_lambda(config))

    initial_epoch = 0
    global_step = 0
    preload = config["preload"]
    model_filename = latest_weights_file_path(config) if preload == 'latest' else get_weights_file_path(config, preload) if preload else None

    if model_filename:
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        global_step = state['global_step']
    else:
        print("No model to preload, starting from scratch")

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_tar.token_to_id('[PAD]'),
                                  label_smoothing=config['label_smoothing']).to(device)

    for epoch in range(initial_epoch, config['num_epochs']):
        model.train()
        train_data_loader.batch_sampler.set_epoch(epoch)

        batch_iterator = tqdm(train_data_loader, desc=f"Processing Epoch {epoch:02d}")
        accum = config['grad_accum_steps']

        for batch_idx, batch in enumerate(batch_iterator):
            encoder_input = batch["encoder_input"].to(device, non_blocking=True)
            decoder_input = batch["decoder_input"].to(device, non_blocking=True)
            encoder_mask = batch["encoder_mask"].to(device, non_blocking=True)
            decoder_mask = batch["decoder_mask"].to(device, non_blocking=True)
            label = batch['label'].to(device, non_blocking=True)

            with autocast(device):
                encoder_output = model.encode(encoder_input, encoder_mask)
                decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
                proj_output = model.project(decoder_output)

            loss = loss_fn(proj_output.float().view(-1, tokenizer_tar.get_vocab_size()), label.view(-1))

            (loss / accum).backward()

            # Update the weights once every `accum` batches (gradients are summed in between).
            if (batch_idx + 1) % accum != 0:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            if global_step % 50 == 0:
                batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})
                writer.add_scalar('train loss', loss.item(), global_step)
                writer.add_scalar('lr', scheduler.get_last_lr()[0], global_step)

            global_step += 1

        optimizer.zero_grad(set_to_none=True)   # drop a leftover partial accumulation at epoch end

        run_validation(model, val_data_loader, val_ds, tokenizer_src, tokenizer_tar, loss_fn, config, device,
                       writer, global_step)

        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'global_step': global_step
        }, model_filename)


if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    config = get_config()

    train_model(config)
