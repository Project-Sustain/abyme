import torch
from torch.utils.data import Dataset, DataLoader

class QDataset(Dataset):
    def __init__(self, golds):
        self.golds = golds
    def __len__(self):
        return len(self.golds)
    def __getitem__(self, i):
        return i, torch.tensor(self.golds[i])