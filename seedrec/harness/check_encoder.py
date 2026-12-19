import json
import numpy as np
import pandas as pd
import sentence_transformers
import torch
from itertools import islice

from harness.encode import load_encoder

N = 5   # cache rows 0..4 are the first train questions (cache order: train, test, validation)

def main():
    with open("../data/version_4.5/qa/train.jsonl") as f:
        rows = [json.loads(line) for line in islice(f, N)]
    texts = [r["question"] for r in rows]
    ids = pd.read_csv("cache/query_ids.csv", index_col=0)["id"].astype(str).tolist()[:N]
    assert ids == [str(r["id"]) for r in rows], f"ERROR: cache ids {ids} != train ids"

    model = load_encoder()
    fresh = model.encode_query(texts, normalize_embeddings=True).astype(np.float32)
    cached = np.load("cache/query_embeddings.npy", mmap_mode="r")[:N].astype(np.float32)
    cos = (fresh * cached).sum(1) / (np.linalg.norm(fresh, axis=1) * np.linalg.norm(cached, axis=1))

    print(f"torch {torch.__version__}, sentence-transformers {sentence_transformers.__version__}, device {model.device}")
    print(f"min cosine {cos.min():.6f}")
    assert cos.min() >= 0.999, f"ERROR: encoder does not reproduce the cache (cosines {cos})"

if __name__ == "__main__":
    main()
