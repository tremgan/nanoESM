import pytest
import torch

from model import ProteinTokenizer, SpecialToken


@pytest.fixture
def tok():
    return ProteinTokenizer()


def test_vocab_ids_are_fixed(tok):
    assert (
        [tok.token2id[t.token] for t in SpecialToken]
        == list(SpecialToken)
        == [0, 1, 2, 3, 4]
    )
    assert tok.token2id["A"] == tok.aa_start_id == 5
    assert tok.vocab_size == 25


def test_encode_adds_specials_and_pads(tok):
    out = tok.encode(["ACD", "KLMN"])
    assert out.shape == (2, 6)
    assert out[0].tolist() == [
        SpecialToken.CLS,
        5,
        6,
        7,
        SpecialToken.EOS,
        SpecialToken.PAD,
    ]
    assert out[1, 0] == SpecialToken.CLS and out[1, -1] == SpecialToken.EOS


def test_encode_rejects_unknown_chars(tok):
    with pytest.raises(ValueError):
        tok.encode(["ACX*"])


def test_roundtrip(tok):
    seqs = ["ACDEFGHIKLMNPQRSTVWY", "A", "KLMN"]
    assert tok.decode(tok.encode(seqs)) == seqs


def test_mask_tokens_stats(tok):
    torch.manual_seed(0)
    x = tok.encode(["ACDKLMNPQR" * 1000, "ACD"])
    masked, labels = tok.mask_tokens(x)
    chosen = labels != -100

    assert not chosen[x < tok.aa_start_id].any()  # specials never chosen
    assert (labels[chosen] == x[chosen]).all()  # labels hold originals
    assert (masked[~chosen] == x[~chosen]).all()  # unchosen untouched
    assert abs(chosen.sum() / (x >= tok.aa_start_id).sum() - 0.15) < 0.02

    frac_mask = (masked[chosen] == SpecialToken.MASK).float().mean()
    frac_same = (masked[chosen] == x[chosen]).float().mean()
    assert abs(frac_mask - 0.8) < 0.03
    assert abs(frac_same - 0.105) < 0.03  # 10% kept + ~0.5% random hits original
    assert (masked >= 0).all() and (masked < tok.vocab_size).all()
