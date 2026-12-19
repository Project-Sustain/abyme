import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, FastRGCNConv, HGTConv, HeteroLinear, MessagePassing
from torch_geometric.utils import softmax

# Toy example to get my bearings with MessagePassing
class BasicGNN(MessagePassing):
    def __init__(self, d_in, d_out):
        super().__init__(aggr="mean")
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, edge_index):
        h = self.lin(x)
        return self.propagate(edge_index, x=h)

    def message(self, x_j):
        return x_j

    def update(self, aggr_out, x):
        return aggr_out + x


'''
    Message Passing: Pass messages both from head->tail and tail->head (NOTE: only if bidirectional edges aren't present like "affects"/"is_affected_by" etc.)
    Node messages are initialized from a uniform random distribution - we don't use semantic embeddings for initialization to keep those views separate
    
        Start: (Fast)RGCNConv, HGTConv, and then the newer HHGT and/or HGT-SLOT architectures
               Afterwards, maybe start looking into Graph Transformers?

    Data Loading: Full-batch processes all N nodes, E edges every step. (E, d) tensor of messages per layer. (d = 1024 fp32), E*4KB >= 40GB per layer
        Use minibatching instead - for a given seed node, sample a bounded neighborhood around them, run GNN on that subgraph
'''

class RelGCN(nn.Module):
    def __init__(self, n_nodes, n_relations, d_q=1024, d=256, hidden=1024, layers=2, seed=0):
        super().__init__()

        g = torch.Generator().manual_seed(seed)
        self.register_buffer("x0", torch.rand(n_nodes, d, generator=g) * 2 - 1, persistent=False)

        self.convs = nn.ModuleList(RGCNConv(d, d, n_relations) for _ in range(layers))
        self.query_net = nn.Sequential(nn.Linear(d_q, hidden), nn.GELU(), nn.Linear(hidden, d))

    def encode_queries(self, Q):
        return F.normalize(self.query_net(Q), dim=-1)[:, None]

    def encode_nodes(self, inputs, rows=None):
        loader = inputs["graph"]
        if rows is not None:                                  # one training step: one subgraph around the candidates
            return self.embed(loader(rows.cpu()))
        return torch.cat([self.embed(b) for b in loader])     # full pass, rows come back in entity_ids.csv order

    def embed(self, sub):
        h = sub.to_homogeneous().to(self.x0.device) # Preserves n_id, edge_type order
        x = self.x0[h.n_id]
        
        for i, conv in enumerate(self.convs):
            x = conv(x, h.edge_index, h.edge_type)
            x = F.gelu(x) if i < len(self.convs) - 1 else x
            
        return F.normalize(x[:sub["entity"].batch_size], dim=-1)

class RelGCNWithTBox(nn.Module):
    def __init__(self, n_nodes, n_relations, n_classes, n_depths, d_q=1024, d=256, hidden=1024, layers=2, seed=0):
        super().__init__()

        with torch.random.fork_rng(): # Keeps RNG stable between TwoTower and TwoTowerWithClasses when using the same seed
            self.class_emb = nn.EmbeddingBag(n_classes + 1, d, mode="sum", padding_idx=n_classes)
            nn.init.zeros_(self.class_emb.weight)

        self.depth_w = nn.Parameter(0.5 ** torch.arange(n_depths))

        g = torch.Generator().manual_seed(seed)
        self.register_buffer("x0", torch.rand(n_nodes, d, generator=g) * 2 - 1, persistent=False)
        self.convs = nn.ModuleList(RGCNConv(d, d, n_relations) for _ in range(layers))
        self.query_net = nn.Sequential(nn.Linear(d_q, hidden), nn.GELU(), nn.Linear(hidden, d))
    
    def encode_queries(self, Q):
        return F.normalize(self.query_net(Q), dim=-1)[:, None]

    def encode_nodes(self, inputs, rows=None):
        loader = inputs["graph"]
        class_embs = inputs["tbox"]
        if rows is not None:                                  # one training step: one subgraph around the candidates
            return self.embed(loader(rows.cpu()), class_embs)
        return torch.cat([self.embed(b, class_embs) for b in loader])     # full pass, rows come back in entity_ids.csv order

    def embed(self, sub, tbox):
        h = sub.to_homogeneous() # Preserves n_id, edge_type order
        tok, depth = tbox[0][h.n_id], tbox[1][h.n_id]
        h, tok, depth = h.to(self.x0.device), tok.to(self.x0.device), depth.to(self.x0.device)

        x = self.x0[h.n_id] + self.class_emb(tok.to(h.n_id.device),
                                             per_sample_weights=self.depth_w[depth.to(h.n_id.device)])

        for i, conv in enumerate(self.convs):
            x = conv(x, h.edge_index, h.edge_type)
            x = F.gelu(x) if i < len(self.convs) - 1 else x
            
        return F.normalize(x[:sub["entity"].batch_size], dim=-1)

    def hierarchy_loss(self, pairs):
        child, parent = pairs.T
        log_p = self.class_boxes.get_pairwise_conditional_prob(parent, child)[:, 0]   # log P(parent | child); note the argument order
        return -log_p.clamp_max(0.0).mean()

class EdgeHGTConv(MessagePassing):
    def __init__(self, d, n_relations, heads=4):
        super().__init__(aggr="add", node_dim=0)
        self.H, self.D = heads, d // heads
        
        self.kqv = nn.Linear(d, 3*d) # Working purely off of <"entity", predicate, "entity">, so only one K/Q/V
        self.k_rel = HeteroLinear(d, d, n_relations, is_sorted=True, bias=False)
        self.v_rel = HeteroLinear(d, d, n_relations, is_sorted=True, bias=False)
        self.mu = nn.Parameter(torch.ones(n_relations, heads))
        self.out = nn.Linear(d, d)
        self.skip = nn.Parameter(torch.ones(()))

    def forward(self, x, edge_index, edge_type):
        k, q, v = self.kqv(x).chunk(3, dim=-1)
        out = self.propagate(edge_index, k=k, q=q, v=v, edge_type=edge_type)
        a = self.skip.sigmoid()
        return a * self.out(F.gelu(out)) + (1-a) * x

    def message(self, k_j, q_i, v_j, edge_type, index, ptr, size_i):
        H, D = self.H, self.D
        k = self.k_rel(k_j, edge_type).view(-1, H, D)
        v = self.v_rel(v_j, edge_type).view(-1, H, D)
        alpha = (q_i.view(-1, H, D) * k).sum(-1) * self.mu[edge_type] / D ** 0.5
        alpha = softmax(alpha, index, ptr, size_i)
        return (v * alpha.unsqueeze(-1)).view(-1, H * D)

class RelHGT(nn.Module):
    def __init__(self, n_nodes, n_relations, d_q=1024, d=256, hidden=1024, layers=2, seed=0, heads=4):
        super().__init__()

        g = torch.Generator().manual_seed(seed)
        self.register_buffer("x0", torch.rand(n_nodes, d, generator=g) * 2 - 1, persistent=False)

        # (in_channels, out_channels, metadata, heads)
        self.convs = nn.ModuleList(EdgeHGTConv(d, n_relations, heads) for _ in range(layers))
        self.query_net = nn.Sequential(nn.Linear(d_q, hidden), nn.GELU(), nn.Linear(hidden, d))

    def encode_queries(self, Q):
        return F.normalize(self.query_net(Q), dim=-1)[:, None]

    def encode_nodes(self, inputs, rows=None):
        loader = inputs["graph"]

        if rows is not None:                                  # one training step: one subgraph around the candidates
            return self.embed(loader(rows.cpu()))
        return torch.cat([self.embed(b) for b in loader])

    def embed(self, sub):
        h = sub.to_homogeneous().to(self.x0.device) # Preserves n_id, edge_type order
        x = self.x0[h.n_id]
        
        for _, conv in enumerate(self.convs):
            x = conv(x, h.edge_index, h.edge_type)
            
        return F.normalize(x[:sub["entity"].batch_size], dim=-1)