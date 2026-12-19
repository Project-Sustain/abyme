import random

import torch
from transformers import AutoTokenizer

from abyme.polar_duck import SPECIAL_TOKENS
from abyme.polar_duck.data import assemble_entities, duck_mask, entity_ids, make_batch, mention_ids, sample_hard

tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-large")
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
S, E, ENT = (tok.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS)
dec = lambda ids: tok.decode(ids).replace(" ", "")

# mention_ids
ids = mention_ids(tok, "The cat sat on", "the mat", "and purred loudly.", 128)
assert dec(ids) == "<s>Thecatsaton[START]themat[END]andpurredloudly.</s>", dec(ids)
words = lambda n, w: " ".join(f"{w}{i}" for i in range(n))
for L in (32, 128):
    for left, right in [(words(300, "l"), words(300, "r")), (words(300, "l"), "r0"), ("l0", words(300, "r")), ("", "")]:
        ids = mention_ids(tok, left, "Big Mention", right, L)
        assert len(ids) <= L and ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
        assert ids.count(S) == 1 and ids.count(E) == 1
long_l = mention_ids(tok, words(300, "l"), "m", "r0", 32)
long_r = mention_ids(tok, "l0", "m", words(300, "r"), 32)
assert len(long_l) == len(long_r) == 32  # spare quota is used on the long side
assert long_l.index(S) > 20 and len(long_r) - long_r.index(E) > 20
d = tok.decode(mention_ids(tok, words(300, "l"), "m", words(300, "r"), 32))
assert "l299" in d and "l0 " not in d and "r0" in d and "r299" not in d  # nearest-left, first-right kept
ids = mention_ids(tok, "a b c", " ".join(["huge"] * 200), "d e f", 32)
assert len(ids) == 32 and ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id and ids.count(S) == ids.count(E) == 1

# stripped-context spacing: mention is a word start; right gets a space unless it opens with closing punctuation
G = "\u0120"
t = lambda x: tok.convert_tokens_to_ids(x)
body = lambda l, m, r: (lambda i: i[i.index(S) + 1 :])(mention_ids(tok, l, m, r, 32))
assert t(",") in body("Paris", "x", ", France") and t(G + ",") not in body("Paris", "x", ", France")
assert t("'s") in body("Obama", "x", "'s visit")
b = body("Soccer", "Japan", "Get Lucky")
assert b[0] == t(G + "Japan") and t(G + "Get") in b
assert body("", "known", "")[0] == t(G + "known")

# entity_ids
for text in ("short text", words(500, "w")):
    ids = entity_ids(tok, "Some Title", text, 64)
    assert ids.count(ENT) == 1 and ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id and len(ids) <= 64
assert dec(entity_ids(tok, "Some Title", "short text", 64)) == "<s>SomeTitle[ENT]shorttext</s>"

# assemble_entities
eids, pos = assemble_entities([5, 6, 5], [[1, 6], [2, 1], [3, 9]], None, random.Random(0))
assert eids[:2] == [5, 6] and pos == [0, 1, 0] and len(eids) == len(set(eids)) == 6 and set(eids) == {1, 2, 3, 5, 6, 9}
rk0 = {1, 2, 3}
assert set(eids[2:5]) == rk0 and eids[5] == 9  # all rank-0 before any rank-1
for cap in (3, 4, 5):
    e, p = assemble_entities([5, 6, 5], [[1, 6], [2, 1], [3, 9]], cap, random.Random(0))
    assert len(e) == cap and [e[j] for j in p] == [5, 6, 5]
a = assemble_entities(list(range(10)), [[10 + i, 20 + i, 30 + i] for i in range(10)], 25, random.Random(1))
assert a == assemble_entities(list(range(10)), [[10 + i, 20 + i, 30 + i] for i in range(10)], 25, random.Random(1))
assert len(a[0]) == 25 and set(a[0][10:20]) == set(range(10, 20))
try:
    assemble_entities([1, 2, 3], [[], [], []], 2, random.Random(0))
    raise SystemExit("cap assert missing")
except AssertionError:
    pass

# sample_hard
nb = list(range(10, 20))
for n in (3, 5, 20):
    s = sample_hard(nb, n, random.Random(n))
    assert len(s) == len(set(s)) == min(n, 10) and set(s) <= set(nb)
assert sample_hard([1, 2], 3, random.Random(0)) in ([1, 2], [2, 1]) and sample_hard([], 3, random.Random(0)) == []

# make_batch
titles = [f"Title {i}" for i in range(12)]
texts = [words(i * 10, "t") for i in range(12)]
rows = [dict(left="a b", mention="m1", right="c"), dict(left=words(50, "x"), mention="m2", right=""), dict(left="", mention="m3", right="y")]
b = make_batch(tok, rows, [4, 7, 4], [[1, 2, 3], [2, 8, 9], [10, 11, 3]], titles, texts, 6, 32, 24, random.Random(0))
B, Em = 3, len(b["eids"])
assert Em == 6 and b["m_ids"].shape == b["m_mask"].shape and b["m_ids"].shape[0] == B and b["m_ids"].shape[1] <= 32
assert b["e_ids"].shape == b["e_mask"].shape and b["e_ids"].shape[0] == Em and b["e_ids"].shape[1] <= 24
for k in ("pos", "eids", "gold"):
    assert b[k].dtype == torch.long
assert b["gold"].tolist() == [4, 7, 4] and b["eids"][b["pos"]].tolist() == [4, 7, 4]
for ids, mask in ((b["m_ids"], b["m_mask"]), (b["e_ids"], b["e_mask"])):
    assert ((ids == tok.pad_token_id) == (mask == 0)).all() and (mask.sum(1) == mask.argmin(1).where(mask.min(1).values == 0, torch.tensor(mask.shape[1]))).all()
    assert (mask.sum(1).max() == mask.shape[1])  # padded to batch max
assert b["e_ids"][b["pos"][0]].tolist()[: 5] == entity_ids(tok, "Title 4", texts[4], 24)[:5]

# duck_mask
nr = torch.tensor([0, 4, 5, 9])
assert duck_mask([0, 1, 2, 3], nr, 5).tolist() == [False, False, True, True]
assert duck_mask(torch.tensor([0, 1]), nr, 0).all()
print("ok")
