import gzip
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from Bio import SeqIO
from torch.utils.data import DataLoader, Dataset

from model import ProteinTokenizer, nanoESM, nanoESMConfig

ROOT = Path(__file__).resolve().parent.parent  # repo root, so paths work from any cwd

CANONICAL = set(ProteinTokenizer.CANONICAL_AAS)


def load_train_val_split(path, val_frac=0.01, seed=0):
    with gzip.open(path, "rt") as f:
        seqs = [str(r.seq) for r in SeqIO.parse(f, "fasta")]
    seqs = [s for s in seqs if set(s).issubset(CANONICAL)]  # drop non-canonical (X, U, B, Z, ...)
    random.Random(seed).shuffle(seqs) # TODO: implement homology-aware splitting, currently leads to data leakage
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
    data_path: Path = ROOT / "data/uniprot_sprot.fasta.gz"
    batch_size: int = 64
    lr: float = 4e-4
    weight_decay: float = 0.01
    max_steps: int = 10_000
    eval_every: int = 500
    eval_batches: int = 20


@torch.no_grad()
def evaluate(model, loader, tokenizer, device, n_batches):
    model.eval()
    losses = []
    for i, seqs in enumerate(loader):
        if i == n_batches:
            break
        inp, labels = tokenizer.mask_tokens(seqs.to(device))
        logits = model(inp)
        losses.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    cfg, model_cfg = TrainingConfig(), nanoESMConfig()
    tokenizer = ProteinTokenizer()

    train, val = load_train_val_split(cfg.data_path)
    train_loader = DataLoader(ProteinDataset(train, model_cfg.max_len), batch_size=cfg.batch_size,
                              shuffle=True, collate_fn=tokenizer.encode)
    val_loader = DataLoader(ProteinDataset(val, model_cfg.max_len), batch_size=cfg.batch_size,
                            collate_fn=tokenizer.encode)

    model = nanoESM(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # ponytail: constant lr, add warmup + cosine decay once the loop is proven

    step = 0
    while step < cfg.max_steps:
        for seqs in train_loader:
            inp, labels = tokenizer.mask_tokens(seqs.to(device))
            loss = F.cross_entropy(model(inp).flatten(0, 1), labels.flatten())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            if step % cfg.eval_every == 0:
                val_loss = evaluate(model, val_loader, tokenizer, device, cfg.eval_batches)
                print(f"step {step} | train {loss.item():.3f} | val {val_loss:.3f} | ppl {torch.tensor(val_loss).exp():.2f}")
            if step == cfg.max_steps:
                break

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "checkpoints/nanoesm.pt")


if __name__ == "__main__":
    main()
