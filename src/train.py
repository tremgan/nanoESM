import gzip
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import tyro
from Bio import SeqIO
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from model import ProteinTokenizer, nanoESM, nanoESMConfig

ROOT = Path(__file__).resolve().parent.parent  # repo root, so paths work from any cwd

CANONICAL = set(ProteinTokenizer.CANONICAL_AAS)


def read_records(path):
    """[(record id, sequence)] for entries made only of canonical amino acids; also used by scripts/uniref50_split.py."""
    with gzip.open(path, "rt") as f:
        records = [(r.id, str(r.seq)) for r in SeqIO.parse(f, "fasta")]
    return [(i, s) for i, s in records if set(s).issubset(CANONICAL)]  # drop non-canonical (X, U, B, Z, ...)


def load_train_val_split(path, val_frac=0.01, seed=0, val_ids=""):
    records = read_records(path)
    if val_ids:  # homology-aware: held-out ids from scripts/uniref50_split.py
        held_out = set((ROOT / val_ids).read_text().split())
        assert held_out <= {i for i, _ in records}, "val_ids contains ids not in the data"
        return [s for i, s in records if i not in held_out], [s for i, s in records if i in held_out]
    seqs = [s for _, s in records]
    random.Random(seed).shuffle(seqs)  # random split leaks homologs between train and val
    n_val = int(len(seqs) * val_frac)
    return seqs[n_val:], seqs[:n_val]


class ProteinDataset(Dataset):
    def __init__(self, seqs, max_len):
        self.seqs = seqs
        self.max_residues = max_len - 2  # room for <cls>/<eos>

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        s = self.seqs[i]
        if len(s) > self.max_residues:  # random crop, as ESM does
            start = random.randrange(len(s) - self.max_residues + 1)
            s = s[start:start + self.max_residues]
        return s




@dataclass
class TrainingConfig:
    data_path: str = str(ROOT / "data/uniprot_sprot.fasta.gz")  # str, not Path: torch.load(weights_only=True) rejects Path
    val_ids: str = ""          # held-out record ids, e.g. data/val_uniref50.txt from scripts/uniref50_split.py; empty = random 1% split
    batch_size: int = 256      # d256-l6 bf16 on a 5060 Ti: 8.7 GB peak, ~575 seq/s (flat from 64 to 384)
    grad_accum_steps: int = 1  # effective batch = 256 * 1 sequences per optimizer step; raise where memory is short (e.g. MPS: 64 * 4)
    lr: float = 5e-4          # peak, reached after warmup
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1  # cosine decays to lr * min_lr_ratio at max_steps
    weight_decay: float = 0.01
    max_steps: int = 10_000
    eval_every: int = 100
    eval_batches: int = 20


def lr_lambda(step, cfg):
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate(model, loader, tokenizer, device, n_batches):
    model.eval()
    losses = []
    py_state = random.getstate()
    random.seed(0)  # same crops and masks every eval, so val curves aren't masking noise
    # CPU RNG is always forked; devices=[] skips the (nonexistent) torch.cpu device-RNG API
    with torch.random.fork_rng(devices=[] if device.type == "cpu" else None, device_type=device.type):
        torch.manual_seed(0)
        for i, seqs in enumerate(loader):
            if i == n_batches:
                break
            inp, labels = tokenizer.mask_tokens(seqs.to(device))
            with autocast(device):
                logits = model(inp)
            losses.append(F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten()).item())
    random.setstate(py_state)
    model.train()
    return sum(losses) / len(losses)


def main(exp: tyro.conf.Positional[str], cfg: TrainingConfig = TrainingConfig(), model_cfg: nanoESMConfig = nanoESMConfig()) -> None:
    """Train nanoESM. Reusing an experiment name resumes it; every config field is a flag, e.g. --lr 5e-4 --d_model 256."""
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    ckpt_dir = ROOT / "checkpoints" / exp  # one folder per experiment: same name resumes, new name starts fresh
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "nanoesm_last.pt"
    ckpt = torch.load(last_path, map_location=device) if last_path.exists() else {}  # auto-resume; delete this file to start fresh

    if ckpt:  # the saved weights fix the architecture; training config comes from the CLI, so chained jobs pass the same flags
        model_cfg = nanoESMConfig(**ckpt["model_cfg"])
    print(cfg, model_cfg, sep="\n")
    tokenizer = ProteinTokenizer()

    train, val = load_train_val_split(cfg.data_path, val_ids=cfg.val_ids)
    train_loader = DataLoader(ProteinDataset(train, model_cfg.max_len), batch_size=cfg.batch_size,
                              shuffle=True, collate_fn=tokenizer.encode)
    val_loader = DataLoader(ProteinDataset(val, model_cfg.max_len), batch_size=cfg.batch_size,
                            collate_fn=tokenizer.encode)

    model = nanoESM(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, cfg))

    def save(name, step, val_loss):
        tmp = ckpt_dir / f"{name}.tmp"
        torch.save({"model": model.state_dict(), "model_cfg": asdict(model_cfg), "train_cfg": asdict(cfg),
                    "step": step, "val_loss": val_loss, "best_val": best_val,
                    "opt": opt.state_dict(), "sched": sched.state_dict()}, tmp)
        tmp.replace(ckpt_dir / name)  # atomic rename: a kill mid-save can't corrupt the old file

    step, micro, train_loss, best_val = 0, 0, 0.0, float("inf")
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"resumed from step {step} (best val {best_val:.3f})")
    # same run dir continues the curve across 60m jobs; purge_step drops points logged after the checkpoint (step is already logged)
    writer = SummaryWriter(ROOT / "runs" / exp, purge_step=step + 1)
    writer.add_text("config", f"`{cfg}`  \n`{model_cfg}`", step)
    opt.zero_grad()
    while step < cfg.max_steps:
        for seqs in train_loader:
            inp, labels = tokenizer.mask_tokens(seqs.to(device))
            with autocast(device):
                logits = model(inp)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten()) / cfg.grad_accum_steps
            loss.backward()
            train_loss += loss.item()
            micro += 1
            if micro % cfg.grad_accum_steps:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1

            if step % cfg.eval_every == 0:
                val_loss = evaluate(model, val_loader, tokenizer, device, cfg.eval_batches)
                train_loss /= cfg.eval_every  # mean over all steps since the last eval, not just the last batch
                if val_loss < best_val:
                    best_val = val_loss
                    save("nanoesm_best.pt", step, val_loss)
                print(f"step {step} | train {train_loss:.3f} | val {val_loss:.3f} | ppl {math.exp(val_loss):.2f} | lr {sched.get_last_lr()[0]:.2e}"
                      + (" | saved best" if best_val == val_loss else ""))
                for k, v in {"train/loss": train_loss, "train/ppl": math.exp(train_loss), "val/loss": val_loss, "val/ppl": math.exp(val_loss),
                             "lr": sched.get_last_lr()[0]}.items():
                    writer.add_scalar(k, v, step)
                save("nanoesm_last.pt", step, val_loss)  # resume point, survives the 60m job limit
                train_loss = 0.0
            if step == cfg.max_steps:
                break

    save("nanoesm_last.pt", step, best_val)
    writer.close()


if __name__ == "__main__":
    tyro.cli(main, config=(tyro.conf.OmitArgPrefixes,), use_underscores=True)
