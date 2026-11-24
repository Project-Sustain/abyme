import torch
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

class TwoTowerWithClasses(TwoTower):
    '''
    Two Tower encoding with class-space projections, inspired by JOIE
    '''

    def __init__(self, d, hidden=1024, n_classes=None, class_dim=128, class_query=False, class_tau=0.05):
        super().__init__(d, hidden)
        with torch.random.fork_rng(): # Keeps RNG stable between TwoTower and TwoTowerWithClasses when using the same seed
            self.class_projection = nn.Linear(d, class_dim, bias=False)
            self.class_params = nn.Parameter(torch.randn(n_classes, class_dim) / class_dim ** 0.5)
            if class_query:
                self.query_class = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, class_dim))
                self.w = nn.Parameter(torch.zeros(()))
        self.class_tau, self.class_query = class_tau, class_query

    def class_logits(self, z):
        return F.normalize(self.class_projection(z), dim=1) @ F.normalize(self.class_params, dim=1).T / self.class_tau

    def encode_queries(self, Q):
        q = self.query_net(Q)
        if self.class_query:
            q = q + self.w * (self.query_class(Q) @ self.class_projection.weight)    # Add a learned query-class residual w*P_C(T)q_c to q
        return q[:, None]