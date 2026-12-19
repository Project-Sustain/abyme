import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig

from abyme.polar_duck import SPECIAL_TOKENS


def _tower(name_or_config, grad_ckpt):
    m = AutoModel.from_config(name_or_config) if isinstance(name_or_config, PretrainedConfig) else AutoModel.from_pretrained(name_or_config)
    if grad_ckpt:
        m.gradient_checkpointing_enable()
    return m


class BiEncoder(nn.Module):
    """BLINK-style bi-encoder: separate RoBERTa towers; output = [CLS] with abs() on the last dim (paper App. C)."""

    def __init__(self, name_or_config, grad_ckpt=False):
        super().__init__()
        self.mention, self.entity = _tower(name_or_config, grad_ckpt), _tower(name_or_config, grad_ckpt)

    @staticmethod
    def _enc(tower, input_ids, attention_mask):
        h = tower(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return torch.cat([h[:, :-1], h[:, -1:].abs()], -1)  # last coordinate >= 0 keeps every polar angle in [0, pi]

    def encode_mentions(self, input_ids, attention_mask):
        return self._enc(self.mention, input_ids, attention_mask)

    def encode_entities(self, input_ids, attention_mask):
        return self._enc(self.entity, input_ids, attention_mask)


def add_special_tokens(tokenizer, model):
    """Add [START]/[END]/[ENT]; new embedding rows = mean of the old rows (RoBERTa has no [unused] slots). Idempotent."""
    n0 = len(tokenizer)
    new = [t for t in SPECIAL_TOKENS if t not in tokenizer.get_vocab()]
    tokenizer.add_special_tokens({"extra_special_tokens": list(tokenizer.extra_special_tokens) + new})
    for tower in (model.mention, model.entity):
        if tower.get_input_embeddings().num_embeddings >= len(tokenizer):
            continue
        mean = tower.get_input_embeddings().weight[:n0].mean(0).detach().clone()
        tower.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
        with torch.no_grad():
            tower.get_input_embeddings().weight[n0:len(tokenizer)] = mean


@torch.no_grad()
def encode_relations(texts_pairs, name, max_len=256, batch_size=64, device="cpu"):
    """Frozen pretrained [CLS] embedding of each (label, description) pair (paper 4.2) -> float32 (R, d)."""
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    out = []
    for i in range(0, len(texts_pairs), batch_size):
        a, b = zip(*texts_pairs[i:i + batch_size])
        x = tok(list(a), [d or "" for d in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        out.append(model(**x).last_hidden_state[:, 0].float().cpu())
    return torch.cat(out)
