import torch
import hydra
import numpy as np
from omegaconf import DictConfig

from trainers.residual_trainer import ResidualTrainer
from utils import load_node_inputs

def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_all(cfg.seed)

    model = hydra.utils.instantiate(cfg.model)
    optimizer = hydra.utils.instantiate(cfg.optimizer, params=model.parameters())
    # train_loader = hydra.utils.instantiate(cfg.train_loader)
    inputs = load_node_inputs(cfg)

    ResidualTrainer(cfg, model, optimizer, cfg.train_data, cfg.eval_data, inputs).train()

if __name__ == "__main__":
    main()