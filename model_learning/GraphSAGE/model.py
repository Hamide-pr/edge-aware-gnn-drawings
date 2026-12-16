"""GraphSAGE node classifier with the network type of EDGNet (Zhang et al., 2023).

Only the node features and the connections are used, not the edge features.
"""
import torch
from torch import nn
from torch_geometric.nn import SAGEConv

WIDTHS = {3: ([32, 64, 128], [32]),
          4: ([32, 64, 128, 256], [128, 32]),
          5: ([32, 64, 128, 256, 512], [256, 128, 32])}


class GraphSAGE(nn.Module):
    def __init__(self, node_dim, classes, layers=5, dropout=0.):
        super().__init__()
        if layers not in WIDTHS:
            raise ValueError('GraphSAGE layers must be 3, 4 or 5 (GS3/GS4/GS5)')
        conv_widths, head_widths = WIDTHS[layers]
        self.convs = nn.ModuleList(); previous = node_dim
        for width in conv_widths:
            self.convs.append(SAGEConv(previous, width, aggr='mean', normalize=False, root_weight=True, project=False))
            previous = width
        head = []
        for width in head_widths:
            head.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)]); previous = width
        head.append(nn.Linear(previous, classes))
        self.head = nn.Sequential(*head); self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        h = data.x
        for conv in self.convs:
            h = self.dropout(torch.relu(conv(h, data.edge_index)))
        return self.head(h)


def build_model(cfg, node_dim, edge_dim, classes):
    """edge_dim is ignored: GraphSAGE uses connections only."""
    return GraphSAGE(node_dim, classes, cfg['layers'], cfg['dropout'])
