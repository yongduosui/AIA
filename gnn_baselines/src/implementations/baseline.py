import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GINConv,
    GCNConv,
    GATConv,
    GCN2Conv,
    global_mean_pool,
    global_add_pool,
)


def edges(b, normalize):
    if not hasattr(b, "full"):
        i = torch.arange(len(b.x), device=b.x.device)
        b.full = torch.cat([b.edge_index, torch.stack([i, i])], dim=1)
    if normalize and (not hasattr(b, "weights")):
        row, col = b.full
        inv = (
            b.x.new_zeros(len(b.x), dtype=torch.float)
            .index_add_(0, col, torch.ones_like(col, dtype=torch.float))
            .rsqrt_()
        )
        b.weights = inv[row] * inv[col]
    return (b.full, b.weights if normalize else None)


class MotifBaseline(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.c = c
        h = c.hidden
        self.project = nn.Linear(1, h) if c.arch == "GCNII" else nn.Identity()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(c.layers):
            d = 1 if i == 0 else h
            if c.arch == "GIN":
                l = GINConv(
                    nn.Sequential(
                        nn.Linear(d, 2 * h), nn.BatchNorm1d(2 * h), nn.ReLU(), nn.Linear(2 * h, h)
                    )
                )
            elif c.arch == "GCN":
                l = GCNConv(d, h, normalize=False, add_self_loops=False)
            elif c.arch == "GCNII":
                l = GCN2Conv(
                    h,
                    alpha=c.alpha,
                    theta=c.theta,
                    layer=i + 1,
                    shared_weights=True,
                    normalize=False,
                    add_self_loops=False,
                )
            elif c.arch == "GAT":
                l = GATConv(d, h // c.heads, heads=c.heads, add_self_loops=False)
            else:
                raise ValueError(c.arch)
            self.layers.append(l)
            self.norms.append(nn.BatchNorm1d(h))
        self.head = nn.Linear(h, 3)

    def forward(self, b, perturb=None, mix=None):
        c = self.c
        x0 = x = self.project(b.x if perturb is None else b.x + perturb)
        for i, (l, n) in enumerate(zip(self.layers, self.norms)):
            if c.arch == "GIN":
                x = l(x, b.edge_index)
            elif c.arch == "GCNII":
                x = l(x, x0, *edges(b, True))
            elif c.arch == "GCN":
                x = l(x, *edges(b, True))
            else:
                x = l(x, edges(b, False)[0])
            x = n(x)
            if i + 1 != c.layers:
                x = F.relu(x)
            x = F.dropout(x, p=c.drop, training=self.training)
        pool = global_mean_pool if c.pool == "mean" else global_add_pool
        if c.pool == "max":
            from torch_geometric.nn import global_max_pool

            pool = global_max_pool
        z = pool(x, b.batch, size=b.num_graphs)
        if mix is not None:
            lam, idx = mix
            z = lam * z + (1 - lam) * z[idx]
        return self.head(z)
