import torch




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

    def mask_tokens(self, input_ids: torch.Tensor, mask_prob: float=0.15):

        masked_ids = input_ids.clone()
        labels = torch.full_like(input_ids, -100) # -100 sentinel value to be ignored by torch CEL


        eligible = (
        (input_ids != self.pad_id)
        & (input_ids != self.cls_id)
        & (input_ids != self.eos_id)
        & (input_ids != self.unk_id)
        )

        # prepare labels for masked positions
        probs = torch.full_like(input_ids, mask_prob, dtype=torch.float)
        mask_indices = torch.bernoulli(probs).bool() & eligible
        labels[mask_indices] = input_ids[mask_indices]


        rand_draw = torch.rand_like(probs)

        replace_with_mask = mask_indices & (rand_draw < 0.8)
        masked_ids[replace_with_mask] = self.mask_id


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