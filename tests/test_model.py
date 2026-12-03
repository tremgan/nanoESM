import math

import pytest
import torch
import torch.nn.functional as F

from model import ProteinTokenizer, apply_rope, nanoESM, nanoESMConfig

CFG = nanoESMConfig(d_model=64, n_blocks=2, n_heads=4)  # small, so tests run fast


@pytest.fixture
def tok():
    return ProteinTokenizer()


@pytest.fixture
def model():
    torch.manual_seed(0)
    return nanoESM(CFG).eval()


def test_logits_shape(tok, model):
    x = tok.encode(["ACD", "KLMN"])
    assert model(x).shape == (2, 6, CFG.vocab_size)


def test_embed_shape_and_logits(tok, model):
    x = tok.encode(["ACD", "KLMN"])
    assert model.embed(x).shape == (2, 6, CFG.d_model)
    assert torch.equal(model(x), model.lm_head(model.embed(x)))


def test_padding_does_not_affect_real_positions(tok, model):
    alone = model(tok.encode(["ACD"]))[0]
    padded = model(tok.encode(["ACD", "ACDEFGHIKLMN"]))[0, : alone.shape[0]]
    assert torch.allclose(alone, padded, atol=1e-5)


def test_outputs_finite_including_pads(tok, model):
    assert torch.isfinite(model(tok.encode(["A", "ACDEFGHIKLMN"]))).all()


def test_lm_head_tied_to_embedding(model):
    assert model.lm_head.weight is model.tok_emb.weight


def test_initial_loss_near_uniform(tok, model):
    torch.manual_seed(0)
    inp, labels = tok.mask_tokens(tok.encode(["ACDEFGHIKLMNPQRSTVWY"] * 8), mask_prob=0.3)
    loss = F.cross_entropy(model(inp).flatten(0, 1), labels.flatten())
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.3


def test_every_param_gets_gradient(tok, model):
    model.train()
    model(tok.encode(["ACD", "KLMN"])).sum().backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert dead == []


def test_model_is_position_aware(tok, model):
    a = model(tok.encode(["ACDK"]))[0]
    b = model(tok.encode(["AKDC"]))[0]  # C and K swapped
    assert not torch.allclose(a[2], b[4], atol=1e-5)


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(16), torch.randn(16)
    rq = apply_rope(q.expand(10, 16))  # same vector at positions 0..9
    rk = apply_rope(k.expand(10, 16))
    assert torch.allclose(rq[2] @ rk[5], rq[4] @ rk[7], atol=1e-5)  # offset 3 both times
    assert not torch.allclose(rq[2] @ rk[5], rq[2] @ rk[6], atol=1e-5)
    assert torch.allclose(apply_rope(q[None])[0], q)  # position 0 is unrotated
