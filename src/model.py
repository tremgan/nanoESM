import torch


def tokenize(seq: str):
    raise NotImplementedError


class ProteinTokenizer:

    SPECIAL_TOKENS = ["<pad>", "<cls>", "<eos>", "<mask>", "<unk>"]
    CANONICAL_AAS = list("ACDEFGHIKLMNPQRSTVWY")

    def __init__(self) -> None:
        self.vocab = self.SPECIAL_TOKENS + self.CANONICAL_AAS
        self.token2id = {tok: i for i, tok in enumerate(self.vocab)}
        self.id2token = {i: tok for i, tok in enumerate(self.vocab)}

        self.pad_id = self.token2id["<pad>"]
        self.cls_id = self.token2id["<cls>"]
        self.eos_id = self.token2id["<eos>"]
        self.mask_id = self.token2id["<mask>"]
        self.unk_id = self.token2id["<unk>"]
        self.aa_start_id = len(self.SPECIAL_TOKENS)
        self.vocab_size = len(self.vocab)


    def encode(self, seqs: list[str]):

        unique_tokens = {token for seq in seqs for token in seq}

        if not unique_tokens.issubset(self.vocab):
            raise ValueError(f'Invalid tokens encountered in seqs, should be in {self.vocab}')

    
        out = [[self.cls_id, *(self.token2id[t] for t in seq), self.eos_id] for seq in seqs]

        max_length = max(len(ids) for ids in out)
        out = [ids + [self.pad_id] * (max_length - len(ids)) for ids in out] # add padding up to longest seq

        return torch.tensor(out)

    def decode(self, ids: torch.Tensor) -> list[str]:
        return [
            ''.join(self.id2token[token_id] for token_id in seq_ids if token_id >= self.aa_start_id)
            for seq_ids in ids.tolist()
        ]