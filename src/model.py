from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class nanoESMConfig:
    vocab_size: int = 25  # ProteinTokenizer().vocab_size
    d_model: int = 256
    n_blocks: int = 6
    n_heads: int = 8
    max_len: int = 512  # longer sequences are randomly cropped to this many tokens (incl. <cls>/<eos>)


class SpecialToken(IntEnum):
    PAD = 0
    CLS = 1
    EOS = 2
    MASK = 3
    UNK = 4

    @property
    def token(self) -> str:
        return f"<{self.name.lower()}>"


class ProteinTokenizer:
    SPECIAL_TOKENS = [t.token for t in SpecialToken]
    CANONICAL_AAS = list("ACDEFGHIKLMNPQRSTVWY")

    vocab = SPECIAL_TOKENS + CANONICAL_AAS
    token2id = {tok: i for i, tok in enumerate(vocab)}
    id2token = {i: tok for i, tok in enumerate(vocab)}

    aa_start_id = len(SPECIAL_TOKENS)
    vocab_size = len(vocab)

    def encode(self, seqs: list[str], return_pad_mask=False):

        unique_tokens = {token for seq in seqs for token in seq}

        if not unique_tokens.issubset(self.vocab):
            raise ValueError(
                f"Invalid tokens encountered in seqs, should be in {self.vocab}"
            )

        out = [
            [SpecialToken.CLS, *(self.token2id[t] for t in seq), SpecialToken.EOS]
            for seq in seqs
        ]

        max_length = max(len(ids) for ids in out)
        out = [
            ids + [SpecialToken.PAD] * (max_length - len(ids)) for ids in out
        ]  # add padding up to longest seq

        out = torch.tensor(out)

        if return_pad_mask:
            return (
                out,
                out == SpecialToken.PAD,
            )  # True = real token, the form SDPA and masked_fill expect
        return out

    def decode(self, ids: torch.Tensor) -> list[str]:
        return [
            "".join(
                self.id2token[token_id]
                for token_id in seq_ids
                if token_id >= self.aa_start_id
            )
            for seq_ids in ids.tolist()
        ]

    def mask_tokens(self, input_ids: torch.Tensor, mask_prob: float = 0.15):

        masked_ids = input_ids.clone()
        labels = torch.full_like(
            input_ids, -100
        )  # -100 sentinel value to be ignored by torch CEL

        eligible = (
            (input_ids != SpecialToken.PAD)
            & (input_ids != SpecialToken.CLS)
            & (input_ids != SpecialToken.EOS)
            & (input_ids != SpecialToken.UNK)
        )

        # prepare labels for masked positions
        probs = torch.full_like(input_ids, mask_prob, dtype=torch.float)
        mask_indices = torch.bernoulli(probs).bool() & eligible
        labels[mask_indices] = input_ids[mask_indices]

        rand_draw = torch.rand_like(probs)

        replace_with_mask = mask_indices & (rand_draw < 0.8)
        masked_ids[replace_with_mask] = SpecialToken.MASK

        # TODO: check if replacing with natural aa frequencies makes more sense
        replace_with_rand = mask_indices & (rand_draw >= 0.8) & (rand_draw < 0.9)
        random_aas = torch.randint(
            self.aa_start_id,
            self.vocab_size,
            size=input_ids.shape,
            device=input_ids.device,
        )
        masked_ids[replace_with_rand] = random_aas[replace_with_rand]

        # Remaining 10% stay unchanged
        return masked_ids, labels


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotary position embedding on (..., L, head_dim): rotates each pair of
    features by an angle proportional to position, so q·k depends on m - n."""
    L, d = x.shape[-2], x.shape[-1]
    inv_freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float) / d)
    angles = torch.arange(L, device=x.device, dtype=torch.float)[:, None] * inv_freq  # (L, d/2)
    cos, sin = angles.cos().repeat(1, 2), angles.sin().repeat(1, 2)                    # (L, d)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)  # rotate_half, as in ESM-2
    return (x * cos + rotated * sin).type_as(x)  # fp32 cos/sin would upcast bf16 q/k under autocast
    # ponytail: cos/sin recomputed every call; cache as buffers if it shows up in a profile


class SelfAttentionHead(nn.Module):
    """Single attention head, written out explicitly for educational value.
    Unused because looping over heads is less efficient (~3.6x slower, more memory):
    MHASelfAttention computes all heads at once with F.scaled_dot_product_attention."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        head_dim = d_model // n_heads
        self.query_proj = nn.Linear(d_model, head_dim)
        self.key_proj = nn.Linear(d_model, head_dim)
        self.value_proj = nn.Linear(d_model, head_dim)

    def forward(self, x, pad_mask=None):

        B, L, D = x.size()

        q = self.query_proj(x)
        k = self.key_proj(x)
        v = self.value_proj(x)

        q, k = apply_rope(q), apply_rope(k)

        att = (q @ k.transpose(-2, -1)) * k.size(-1) ** -0.5  # scaled self-attention

        if pad_mask is not None:  # mask padding if applicable
            att = att.masked_fill(pad_mask[:, None, :], float("-inf"))

        att = F.softmax(att, dim=-1)

        y = att @ v

        return y


class MHASelfAttention(nn.Module):
    def __init__(self, n_heads, d_model) -> None:
        super().__init__()

        self.n_heads = n_heads
        self.d_model = d_model

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)  # all heads' q, k, v in one matmul
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, pad_mask=None):
        B, L, D = x.size()
        q, k, v = self.qkv_proj(x).view(B, L, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)  # each (B, H, L, head_dim)
        q, k = apply_rope(q), apply_rope(k)

        attn_mask = None if pad_mask is None else ~pad_mask[:, None, None, :]  # True = may attend; padded keys masked
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, D))


class MLP(nn.Module):
    def __init__(self, d_model) -> None:
        super().__init__()

        self.fc_in = nn.Linear(d_model, 4 * d_model)
        self.fc_out = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        return self.fc_out(F.gelu(self.fc_in(x)))


class TransformerBlock(nn.Module):
    def __init__(self, n_heads, d_model) -> None:
        super().__init__()

        self.n_heads = n_heads
        self.mha = MHASelfAttention(n_heads=n_heads, d_model=d_model)

        self.mlp = MLP(d_model=d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, pad_mask=None):  # pre-LN, as in ESM-2
        x = x + self.mha(self.ln1(x), pad_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class nanoESM(nn.Module):
    def __init__(self, config: nanoESMConfig) -> None:
        super().__init__()

        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=SpecialToken.PAD)
        self.blocks = nn.ModuleList(
            TransformerBlock(n_heads=self.config.n_heads, d_model=self.config.d_model)
            for _ in range(self.config.n_blocks)
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        # default std=1 would make tied logits ~±16 at init (loss ~150 instead of ln(25))
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[SpecialToken.PAD].zero_()

    def embed(self, tokens):
        """Final hidden states (batch, length, d_model), for finetuning heads."""
        pad_mask = tokens == SpecialToken.PAD

        x = self.tok_emb(tokens)
        for b in self.blocks:
            x = b(x, pad_mask)

        return self.ln_f(x)

    def forward(self, tokens):
        return self.lm_head(self.embed(tokens))
