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


def test_split_by_val_ids(tmp_path):
    path = tmp_path / "toy.fasta.gz"
    with gzip.open(path, "wt") as f:
        f.write(">p1\nACD\n>p2\nEFG\n>p3\nHIK\n>p4\nAXC\n")
    ids = tmp_path / "val.txt"
    ids.write_text("p2\n")  # p4 (non-canonical) is dropped before splitting
    train, val = load_train_val_split(path, val_ids=str(ids))
    assert (train, val) == (["ACD", "HIK"], ["EFG"])
