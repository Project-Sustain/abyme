import torch
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

from trainers.residual_trainer import ResidualTrainer
from utils import load_node_inputs, load_class_labels, shuffle_classes

def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_all(cfg.seed)

    Y = None
    if OmegaConf.select(cfg, "node.class_dim") is not None:
        Y, vocab = load_class_labels(cfg)
        with open_dict(cfg):
            cfg.model.n_classes = len(vocab)

        if OmegaConf.select(cfg, "loss.class_shuffle"):
            shuffle_classes(cfg, Y, vocab)

    inputs = load_node_inputs(cfg)
    if "graph" in inputs:
        data = inputs["graph"].data
        with open_dict(cfg):
            cfg.model.n_nodes = data["entity"].num_nodes
            cfg.model.n_relations = len(data.edge_types)

    if "tbox" in inputs:
        data = inputs["tbox"]
        with open_dict(cfg):
            cfg.model.n_classes = data[3]
            cfg.model.n_depths = data[4]

    model = hydra.utils.instantiate(cfg.model)
    optimizer = hydra.utils.instantiate(cfg.optimizer, params=model.parameters())
    # train_loader = hydra.utils.instantiate(cfg.train_loader)

    ResidualTrainer(cfg, model, optimizer, cfg.train_data, cfg.eval_data, inputs, classes=data[0], pairs=data[2]).train()

if __name__ == "__main__":
    main()