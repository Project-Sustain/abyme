import torch
import hydra
import numpy as np
import pandas as pd

from omegaconf import DictConfig, OmegaConf

from models.gfmrag_ner.process_qa import read_questions, write_jsonl
from utils import load_node_inputs

ENTITY_ID_CACHE = "cache/entity_ids.csv"
QUERY_ID_CACHE = "cache/query_ids.csv"

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    entity_ids = pd.read_csv(ENTITY_ID_CACHE, index_col=0)["entity"].tolist()
    questions = read_questions(cfg)
    assert cfg.variant == "orig", "ERROR: cache/query_embeddings.npy holds the orig questions only"
    question_ids = pd.read_csv(QUERY_ID_CACHE, index_col=0, dtype={"id": str})     # index = row in query_embeddings.npy
    question_ids = question_ids[question_ids["split"] == cfg.split]
    rows = pd.Series(question_ids.index, index=question_ids["id"]).loc[questions["id"]].to_numpy()
    Q = torch.from_numpy(np.load("cache/query_embeddings.npy", mmap_mode="r")[rows])

    if OmegaConf.select(cfg, "model._target_") is None:
        print("No model target found, running text-only ranking...")
        nodes = rank_text_only(cfg, Q, entity_ids, questions)
    else:
        nodes = rank_model(cfg, Q, entity_ids, questions)
    print(f"Writing ranking results to {cfg.rankings_path}...")
    write_jsonl(cfg.rankings_path, [{"id": i, "nodes": n, "intents": [0] * len(n)} for i, n in zip(questions["id"], nodes)])

def rank_model(cfg, Q, entity_ids, questions):

    checkpoint = torch.load(cfg.model_path, weights_only=True, map_location=cfg.device)
    model = hydra.utils.instantiate(OmegaConf.create(checkpoint["cfg"]).model)
    model.load_state_dict(checkpoint["model"]); model.to(device=cfg.device) 
    model.eval()

    inputs = load_node_inputs(cfg) # Retrieve the per-entity information we need for a given run
    inputs = {view: x.to(cfg.device) if torch.is_tensor(x) else x for view, x in inputs.items()} # Put the inputs on-device before anything else
    if "graph" in inputs:
        assert checkpoint["cfg"]["model"]["n_nodes"] == inputs["graph"].data["entity"].num_nodes

    with torch.inference_mode():
        torch.manual_seed(cfg.seed)

        xE = model.encode_nodes(inputs) # Those representations are handed over to the model to unpack
        nodes = []
        for chunk in range(0, len(Q), 256): # Evaluate 256 queries at a time
            b = Q[chunk:chunk+256].to(cfg.device, xE.dtype)
            xQ = model.encode_queries(b)

            idx = torch.topk(xQ[:,0].to(xE.device, xE.dtype) @ xE.T, cfg.budget, dim=1).indices
            nodes += [[entity_ids[j] for j in row] for row in idx.tolist()]
    return nodes

def rank_text_only(cfg, Q, entity_ids, questions):
    '''Text-only ranker with no model checkpoint'''

    E = torch.from_numpy(np.load("cache/entity_embeddings.npy"))
    E = E.cuda() if torch.cuda.is_available() else E.float()
    nodes = []

    for chunk in range(0, len(Q), 256): # Search over 256 queries at a time
        idx = torch.topk(Q[chunk:chunk+256].to(E.device, E.dtype) @ E.T, cfg.budget, dim=1).indices
        nodes += [[entity_ids[j] for j in row] for row in idx.tolist()]
    return nodes

if __name__ == "__main__":
    main()
