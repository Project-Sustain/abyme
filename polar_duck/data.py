"""Batch construction for Duck stages 1-3: BLINK-style mention/entity encodings and entity-pool assembly."""
import torch

from abyme.polar_duck import SPECIAL_TOKENS  # noqa: F401  (callers add these to the tokenizer)

START, END, ENT = SPECIAL_TOKENS


def mention_ids(tok, left, mention, right, max_len):
    """BLINK get_context_representation (data_process.py) on RoBERTa ids."""
    # RoBERTa BPE is whitespace-sensitive and datasets store contexts stripped: mention is always a word start,
    # right gets a space unless it opens with closing punctuation; left is right-stripped.
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    # BLINK never truncates the mention (it would break its own length assert); cap it to leave room for 4 specials.
    m = enc(" " + mention.strip())[: max_len - 4]
    m = [tok.convert_tokens_to_ids(START)] + m + [tok.convert_tokens_to_ids(END)]
    lt = enc(left.rstrip())
    rt = enc((" " if right.strip()[:1] not in ",.;:!?)]}%'\"" else "") + right.strip()) if right.strip() else []
    lq = max((max_len - len(m)) // 2 - 1, 0)
    rq = max_len - len(m) - lq - 2
    if len(lt) <= lq:
        rq += lq - len(lt)  # left spare quota goes to the right
    elif len(rt) <= rq:
        lq += rq - len(rt)
    # explicit slices: lt[-0:] would keep everything
    return [tok.cls_token_id] + lt[len(lt) - min(lq, len(lt)):] + m + rt[:rq] + [tok.sep_token_id]


def entity_ids(tok, title, text, max_len):
    """BLINK get_candidate_representation: [CLS] title [ENT] text [SEP], text truncated first."""
    body = tok(title.strip(), add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids(ENT)]
    body += tok(" " + text.strip(), add_special_tokens=False)["input_ids"]
    return [tok.cls_token_id] + body[: max_len - 2] + [tok.sep_token_id]


def assemble_entities(golds, negs, cap, rng):
    """Entity pool for a batch: unique golds, then negatives round-robin by rank (App. D). Returns (eids, pos)."""
    eids = list(dict.fromkeys(golds))
    assert cap is None or len(eids) <= cap, "golds alone exceed the entity cap"
    seen = set(eids)
    order = list(range(len(golds)))
    rng.shuffle(order)
    for rank in range(max(map(len, negs), default=0)):
        for i in order:
            if cap is not None and len(eids) >= cap:
                break
            if rank < len(negs[i]) and negs[i][rank] not in seen:
                seen.add(negs[i][rank])
                eids.append(negs[i][rank])
    idx = {e: j for j, e in enumerate(eids)}
    return eids, [idx[g] for g in golds]


def sample_hard(neighbours, n, rng):
    """n distinct hard negatives from an entity's mined neighbours (fewer if fewer exist)."""
    return rng.sample(list(neighbours), min(n, len(neighbours)))


def _pad(tok, seqs):
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids, mask


def make_batch(tok, rows, gold_eids, neg_lists, ent_title, ent_text, cap, n_m, n_e, rng):
    eids, pos = assemble_entities(gold_eids, neg_lists, cap, rng)
    m_ids, m_mask = _pad(tok, [mention_ids(tok, r["left"], r["mention"], r["right"], n_m) for r in rows])
    e_ids, e_mask = _pad(tok, [entity_ids(tok, ent_title[e], ent_text[e], n_e) for e in eids])
    return dict(m_ids=m_ids, m_mask=m_mask, e_ids=e_ids, e_mask=e_mask, pos=torch.tensor(pos),
                eids=torch.tensor(eids), gold=torch.tensor(gold_eids))


def duck_mask(gold_eids, n_rels, min_rels):
    """Duck terms only for mentions whose gold has >= min_rels relations (App. D; 5 in stages 1-2, 0 in stage 3)."""
    return torch.as_tensor(n_rels)[torch.as_tensor(gold_eids)] >= min_rels
