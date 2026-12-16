"""GPS graph transformer (Rampasek et al., 2022): GINE layers combined with global
attention over all traces of a drawing.
"""
from torch import nn
from torch_geometric.nn import GINEConv, GPSConv


class GPS(nn.Module):
    def __init__(self, node_dim, edge_dim, classes, hidden=128, layers=3, dropout=.2, heads=4, attention='multihead'):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must be divisible by heads')
        self.nodes = nn.Linear(node_dim, hidden)
        self.edges = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList()
        for _ in range(layers):
            local = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)), train_eps=True)
            self.layers.append(GPSConv(hidden, local, heads=heads, dropout=dropout, attn_type=attention,
                                       norm='layer_norm', norm_kwargs={'mode': 'node'}))
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, classes))

    def forward(self, data):
        h = self.nodes(data.x); e = self.edges(data.edge_attr)
        for layer in self.layers:
            h = layer(h, data.edge_index, data.batch, edge_attr=e)
        return self.head(h)


def build_model(cfg, node_dim, edge_dim, classes):
    return GPS(node_dim, edge_dim, classes, cfg['hidden'], cfg['layers'], cfg['dropout'], cfg['heads'], cfg['attention'])
