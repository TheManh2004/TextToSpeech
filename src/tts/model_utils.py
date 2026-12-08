import torch
from torch import nn

from .text import base_char


def extend_text_embeddings(model, tokenizer) -> int:
    """Grow SpeechT5's text embedding table to match a tokenizer with added characters.

    New rows start from the embedding of the base letter ('ế' starts as 'e'),
    or the mean embedding when there is no base letter. Returns the number of rows added.
    """
    emb = model.speecht5.encoder.prenet.embed_tokens
    old_n, dim = emb.weight.shape
    new_n = len(tokenizer)
    if new_n <= old_n:
        return 0

    new = nn.Embedding(new_n, dim, padding_idx=emb.padding_idx)
    new.to(emb.weight.device, dtype=emb.weight.dtype)
    with torch.no_grad():
        new.weight[:old_n] = emb.weight
        mean = emb.weight.mean(dim=0)
        unk = tokenizer.unk_token_id
        for idx in range(old_n, new_n):
            tok = tokenizer.convert_ids_to_tokens(idx) or ""
            bid = tokenizer.convert_tokens_to_ids(base_char(tok)) if tok else unk
            new.weight[idx] = emb.weight[bid] if bid is not None and bid != unk and bid < old_n else mean

    model.speecht5.encoder.prenet.embed_tokens = new
    model.config.vocab_size = new_n
    return new_n - old_n
