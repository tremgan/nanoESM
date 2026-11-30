import gzip

from train import ProteinDataset, load_train_val_split


def test_load_train_val_split_and_crop(tmp_path):
    path = tmp_path / "toy.fasta.gz"
    with gzip.open(path, "wt") as f:
        f.write(">a\nACDEF\nGHIK\n>b\nAXC\n>c\n" + "M" * 50 + "\n" + ">d\nKLMN\n" * 97)
    train, val = load_train_val_split(path, val_frac=0.1)
    assert len(train) + len(val) == 99            # "AXC" dropped
    assert "ACDEFGHIK" in train + val             # multi-line record joined
    ds = ProteinDataset(train + val, max_len=12)
    assert all(len(ds[i]) <= 10 for i in range(len(ds)))
