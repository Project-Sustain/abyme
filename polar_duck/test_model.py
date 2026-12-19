import torch
from transformers import AutoTokenizer, RobertaConfig

from abyme.polar_duck import SPECIAL_TOKENS
from abyme.polar_duck.model import BiEncoder, add_special_tokens

tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-large")
n0 = len(tok)
cfg = RobertaConfig(vocab_size=n0, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
model = BiEncoder(cfg)
assert not set(map(id, model.mention.parameters())) & set(map(id, model.entity.parameters()))

old = model.entity.embeddings.word_embeddings.weight[:n0].mean(0).clone()
add_special_tokens(tok, model)
assert len(tok) == n0 + 3 and all(t in tok.get_vocab() for t in SPECIAL_TOKENS)
for tower in (model.mention, model.entity):
    w = tower.embeddings.word_embeddings.weight
    assert w.shape[0] % 8 == 0 and w.shape[0] >= n0 + 3
for i in range(3):
    assert torch.allclose(model.entity.embeddings.word_embeddings.weight[n0 + i], old, atol=1e-6)
rows = model.mention.embeddings.word_embeddings.weight.shape[0]
add_special_tokens(tok, model)
assert len(tok) == n0 + 3 and model.mention.embeddings.word_embeddings.weight.shape[0] == rows

x = tok(["a [START] b [END]", "hello"], padding=True, return_tensors="pt")
assert (x["input_ids"] >= n0).any()
for f in (model.encode_mentions, model.encode_entities):
    out = f(x["input_ids"], x["attention_mask"])
    assert out.shape == (2, 64) and (out[:, -1] >= 0).all()
print("ok")
