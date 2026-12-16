"""GINE node classifier (Hu et al., 2020) that uses the edge features."""
import torch
from torch import nn
from torch_geometric.nn import GINEConv


class GINE(nn.Module):
    def __init__(self, node_dim, edge_dim, classes, hidden=128, layers=3, dropout=.2):
        super().__init__(); self.dropout = nn.Dropout(dropout)
        self.nodes = nn.Linear(node_dim, hidden)
        self.edges = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                                             train_eps=True) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, classes))

    def forward(self, data):
        h = self.nodes(data.x); e = self.edges(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h = self.dropout(torch.relu(norm(conv(h, data.edge_index, e))))
        return self.head(h)


def build_model(cfg, node_dim, edge_dim, classes):
    return GINE(node_dim, edge_dim, classes, cfg['hidden'], cfg['layers'], cfg['dropout'])
