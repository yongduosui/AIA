from torch import nn
from torch.nn import functional as F
import torch
from torch_geometric.nn import GATConv, GCNConv, GCN2Conv


class MaskGAT(GATConv):

    def message(self, x_j, alpha):
        if self.gate is not None:
            alpha = alpha * self.gate
        return x_j * alpha.unsqueeze(-1)


class Layer(nn.Module):

    def __init__(self, c, d, layer):
        super().__init__()
        self.c = c
        h = c.hidden
        if c.arch == "GCN":
            self.op = GCNConv(d, h, normalize=False, add_self_loops=False)
            if c.ogb_root:
                self.root_emb = nn.Embedding(1, h)
        elif c.arch == "GCNII":
            self.op = GCN2Conv(
                h, c.alpha, theta=c.theta, layer=layer, normalize=False, add_self_loops=False
            )
        elif c.arch == "GAT":
            self.op = MaskGAT(
                d,
                h // c.heads,
                heads=c.heads,
                dropout=0.0,
                edge_dim=h if c.mol else None,
                add_self_loops=False,
            )
        elif c.arch == "GIN" and c.mol:
            self.op = GINConv(h)
        else:
            raise ValueError(c.arch)
        if c.mol and c.arch != "GIN":
            self.bond = BondEncoder(h)

    def forward(self, x, x0, edge, full, weight, attr, mask):
        c = self.c
        if c.arch == "GIN":
            return self.op(x, edge, attr, mask)
        if c.arch == "GAT":
            self.op.gate = None if mask is None else torch.cat([mask, mask.new_ones((len(x), 1))])
            ea = None if attr is None else torch.cat([self.bond(attr), x.new_zeros(x.shape)])
            y = self.op(x, full, ea)
            self.op.gate = None
            return y
        if not c.mol:
            return self.op(x, x0, full, weight) if c.arch == "GCNII" else self.op(x, full, weight)
        op = self.op
        z = op.lin(x) if c.arch == "GCN" else x
        if c.ogb_root:
            z = z + op.bias
        src, dst = edge
        msg = F.relu(z.index_select(0, src) + self.bond(attr))
        y = (F.relu(z + self.root_emb.weight) if c.ogb_root else z) * weight[edge.size(1) :, None]
        y = y.index_add(0, dst, msg * weight[: edge.size(1), None])
        if c.arch == "GCN":
            return y if c.ogb_root else y + op.bias
        y = (1 - op.alpha) * y + op.alpha * x0
        return torch.addmm(y, y, op.weight1, beta=1 - op.beta, alpha=op.beta)


class Block(nn.Module):

    def __init__(self, c, first=True, n=2, offset=0):
        super().__init__()
        self.c = c
        h = c.hidden
        self.first = first
        if c.mol and first:
            self.encode = AtomEncoder(h)
        elif first and c.arch == "GCNII":
            self.encode = nn.Linear(1, h)
        else:
            self.encode = nn.Identity()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n):
            d = 1 if first and (not c.mol) and (c.arch != "GCNII") and (not i) else h
            self.layers.append(Layer(c, d, i + 1 + offset))
            self.norms.append(nn.BatchNorm1d(h))

    def forward(self, x, edge, *args, perturb=None):
        c = self.c
        if c.mol:
            attr, batch, *args = args
        else:
            attr = None
        node, mask = args if args else (None, None)
        if not self.first:
            x, anchor = x
        x = self.encode(x)
        if perturb is not None:
            x = x + perturb
        if node is not None:
            x = x * node
        x0 = x if self.first else anchor if node is None else anchor * node
        full = weight = None
        if c.arch != "GIN":
            i = torch.arange(len(x), device=x.device)
            full = torch.cat([edge, torch.stack((i, i))], dim=1)
            if c.arch != "GAT":
                row, col = full
                if c.renorm and mask is not None:
                    raw = torch.cat([mask.view(-1), x.new_ones(len(x))])
                    inv = x.new_zeros(len(x)).index_add_(0, col, raw).rsqrt_()
                    weight = inv[row] * raw * inv[col]
                else:
                    inv = x.new_zeros(len(x)).index_add_(0, col, x.new_ones(len(col))).rsqrt_()
                    weight = inv[row] * inv[col]
                    if mask is not None:
                        weight = weight * torch.cat([mask.view(-1), x.new_ones(len(x))])
        for i, (l, norm) in enumerate(zip(self.layers, self.norms)):
            out = norm(l(x, x0, edge, full, weight, attr, mask))
            if self.first or i + 1 < len(self.layers):
                out = F.relu(out)
            out = F.dropout(out, p=c.drop, training=self.training)
            x = out + x if c.mol else out
        return (x, x0) if self.first else x
