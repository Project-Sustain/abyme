import json
import numpy as np
import pandas as pd
import argparse
from torch import bfloat16

from pathlib import Path
from sentence_transformers import SentenceTransformer

from data.build_qa import id_name

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


DEFAULT_MODEL= "Qwen/Qwen3-Embedding-0.6B"
ENTITIES = ["text_entities.tsv"]
QUERIES = ["train.jsonl", "test.jsonl", "validation.jsonl"]

# Fetch YAGO .ttl files, queries from args, embedding model to use w/ defaults
def encode(yago_path, query_path, model_name=DEFAULT_MODEL):

    # Load in SentenceTransformer + data files
    entity_ids, entity_texts = load_entity_text(yago_path)
    query_ids, query_texts = load_queries(query_path)

    entity_ids.to_csv(f"cache/entity_ids.csv", index=True)
    query_ids.to_csv(f"cache/query_ids.csv", index=True)

    model = SentenceTransformer(model_name, model_kwargs={"torch_dtype": bfloat16})
    model.max_seq_length = 1024

    node_embs = model.encode_document(entity_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    np.save(f"cache/entity_embeddings.npy", node_embs.astype(np.float16))
    del node_embs
    
    query_embs = model.encode_query(query_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    np.save(f"cache/query_embeddings.npy", query_embs.astype(np.float16))
    del query_embs

def load_entity_text(yago_path):
    directory = Path(yago_path)

    data = pd.concat(
        (pd.read_csv(directory / filename, sep="\t", converters={c: json.loads for c in ("label", "comment", "alternativeName")}) for filename in ENTITIES), 
        ignore_index=True
    )

    name = data["entity"].map(lambda x: id_name(x))
    comment = data["comment"].str[0]                   # NaN when the list is empty

    alts = data["alternativeName"].str.join(", ")             # "" when the list is empty
    text = ("Name: " + name
            + ("\nComment: " + comment).fillna("")     # NaN + text stays NaN, so the line drops out
            + ("\nAlternate Names: " + alts).where(alts != "", ""))
    return data["entity"], text.tolist()

def load_queries(query_path):
    directory = Path(query_path)
    data = pd.concat(
        (pd.read_json(directory / filename, lines=True) for filename in QUERIES), 
        ignore_index=True
    )

    data = data[["id", "question"]]
    return data["id"], data["question"].to_list()

# Push embeddings to vector DB of choice (Chroma, Milvus, etc.) OR store them as flat [id, [embedding]] .pth files

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("yago_path")
    parser.add_argument("query_path")
    parser.add_argument("-e", "--encoder")

    args = parser.parse_args() 
    encode(yago_path=args.yago_path, query_path=args.query_path)