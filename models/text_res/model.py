import torch.nn as nn
import torch.nn.functional as F

class Residual(nn.Module):
    def __init__(self, d, hidden=1024) -> None:
        super().__init__()
        self.net = nn.Sequential(
                                nn.Linear(d, hidden),
                                nn.GELU(),
                                nn.Dropout(p=0.2),
                                nn.Linear(hidden, d)
                                 )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, x):
        return F.normalize(x + self.net(x), dim=-1)

class TwoTower(nn.Module):
    def __init__(self, d, hidden=1024) -> None:
        super().__init__()
        self.query_net = Residual(d, hidden)
        self.entity_net = Residual(d, hidden)

    def encode_nodes(self, inputs, rows=None):
        x = inputs["text"] if rows is None else inputs["text"][rows]
        return self.entity_net(x)

    def encode_queries(self, Q):
        return self.query_net(Q)[:, None]