import logging
import os
from ABC import ABC, abstractmethod
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

class BaseTrainer(ABC):

    def __init__(
            self,
            cfg,
            model,
            optimizer,
            train_loader,
            eval_loader,
            **kwargs
    ) -> None:
        self.cfg = cfg

        self.state