import torch
from torch import nn
from torch_geometric.nn import GCN2Conv, GATConv, AGNNConv, global_mean_pool


class Net(nn.Module):

    def __init__(self, c):
        super().__init__()
        h = c.hidden
        self.c = c
        self.project = nn.Identity() if c.arch == "GAT" else nn.Linear(1, h)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(c.layers):
            if c.arch == "GCNII":
                l = GCN2Conv(
                    h,
                    alpha=c.alpha,
                    theta=c.theta,
                    layer=i + 1,
                    shared_weights=True,
                    normalize=True,
                    add_self_loops=True,
                )
            elif c.arch == "GAT":
                l = GATConv(h if i else 1, h // c.heads, heads=c.heads, add_self_loops=True)
            else:
                assert c.arch == "AGNN"
                l = AGNNConv(requires_grad=True, add_self_loops=True)
            self.layers.append(l)
            self.norms.append(nn.Identity() if c.arch == "AGNN" else nn.BatchNorm1d(h))
        self.head = nn.Linear(h, 3)

    def forward(self, b):
        c = self.c
        x = self.project(b.x)
        x0 = x
        if c.arch == "AGNN":
            x = torch.relu(x)
        for i, (l, norm) in enumerate(zip(self.layers, self.norms)):
            x = norm(l(x, x0, b.edge_index) if c.arch == "GCNII" else l(x, b.edge_index))
            if c.arch != "AGNN":
                if i + 1 < c.layers:
                    x = x.relu()
                x = nn.functional.dropout(x, p=c.drop, training=self.training)
        if c.arch == "AGNN":
            x = nn.functional.dropout(x, p=c.drop, training=self.training)
        return self.head(global_mean_pool(x, b.batch, size=b.num_graphs))
