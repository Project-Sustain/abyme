import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, FastRGCNConv, HGTConv, MessagePassing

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
            NOTE: Does minibatch sampling have noticable effects on representaiton? Since we're cutting down to just the L-hop neighborhood, the full graph context isn't captured in message-passing per node
            As such, the GNN embedding won't capture signals from the global structure of the graph.
            Granted, it's already been emperically shown that GNNs categorically suffer from over-squashing and over-smoothing, even on multi-relational knowledge graphs ("Weisfeiler and Leman Go Relational", Barcelo et al., 2022), 
            so this might be moot.
        Start with sampling L-hop neighborhood excluding rdf:type edges to isolate the taxonomy from the rest of the graph, assumedly L > # GNN layers?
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