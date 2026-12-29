"""AIA's published 2+2 backbone split. Only the prediction backbone is exchanged.
The mask generators keep their original GIN encoders for each dataset.
"""

import math, torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_add_pool, GATConv, GCNConv, GCN2Conv
from .atom import AtomEncoder, BondEncoder
from .mol import GINConv
from .syn_aia import CausalAdvGNNSyn
from .mol_aia import CausalAdvGNNMol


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
        x = self.encode(x)
        if perturb is not None:
            x = x + perturb
        if node is not None:
            x = x * node
        x0 = x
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
            if i + 1 < len(self.layers):
                out = F.relu(out)
            out = F.dropout(out, p=c.drop, training=self.training)
            x = out + x if c.mol else out
        return x


class MoleculeBaseline(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.encoder = Block(c, n=c.layers)
        self.pool = global_mean_pool if c.pool == "mean" else global_add_pool
        self.head = nn.Linear(c.hidden, 1)

    def forward(self, b, perturb=None, mix=None):
        x = self.encoder(b.x, b.edge_index, b.edge_attr, b.batch, perturb=perturb)
        z = self.pool(x, b.batch, size=b.num_graphs)
        if mix is not None:
            lam, idx = mix
            z = lam * z + (1 - lam) * z[idx]
        return self.head(z).view(-1)


def kaiming(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class AIA(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.c = c
        if c.mol:
            self.core = CausalAdvGNNMol(
                1,
                emb_dim=c.hidden,
                cau_gamma=c.ratio,
                adv_gamma_node=1.0,
                adv_gamma_edge=c.edge_ratio,
            )
        else:
            self.core = CausalAdvGNNSyn(
                3,
                1,
                emb_dim=c.hidden,
                dropout_rate=c.drop,
                cau_gamma=c.ratio,
                adv_gamma=1.0,
                adv_gamma_edge=c.edge_ratio,
            )
        m = self.core
        if c.arch != "GIN":
            m.graph_front = Block(c, True)
            m.graph_backs = Block(c, False, offset=2)
        if c.pool == "sum":
            m.pool = global_add_pool
        if c.mol:
            for module in m.modules():
                if hasattr(module, "drop_ratio"):
                    module.drop_ratio = c.drop
            if getattr(c, "implementation", None) != "molecule_loader":
                m.apply(kaiming)
        self.separate = (m.graph_front, m.graph_backs, m.causaler, m.predictor)

    @property
    def attacker(self):
        return self.core.attacker

    def forward(self, b):
        z = self.core.forward_causal(b)
        return z.flatten() if self.c.mol else z

    fields = [
        "causal_ce",
        "combined_ce",
        "mask_reg",
        "attack_ce",
        "distance",
        "attack_reg",
        "node_keep",
        "edge_keep",
        "node_adv",
        "edge_adv",
        "predictor_grad",
        "attacker_grad",
        "update_fraction",
    ]

    def alternate(self, b, opts, criterion):
        c = self.c
        m = self.core
        for mod in self.separate:
            mod.train().requires_grad_(True)
        m.attacker.eval().requires_grad_(False)
        opts[0].zero_grad(set_to_none=True)
        y = b.y[:, None] if c.mol else b.y
        ca = m.forward_advcausal(b)
        l1 = criterion(ca["pred_cau"], y)
        l2 = criterion(ca["pred_com"], y)
        obj = l1 + l2 + ca["cau_loss_reg"] * c.creg

        def grad(o):
            g = [p.grad for group in o.param_groups for p in group["params"] if p.grad is not None]
            return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(g)))

        obj.backward()
        g0 = grad(opts[0])
        if c.clip:
            torch.nn.utils.clip_grad_norm_(
                [p for m0 in self.separate for p in m0.parameters()], c.clip, foreach=True
            )
        opts[0].step()
        for mod in self.separate:
            mod.eval().requires_grad_(False)
        m.attacker.train().requires_grad_(True)
        opts[1].zero_grad(set_to_none=True)
        update = self.epoch > c.warm
        with torch.set_grad_enabled(update):
            a = m.forward_attack(b)
            l3 = criterion(a["pred_adv"], y)
            adv = -l3 + c.dis * a["loss_dis"] + c.areg * a["adv_loss_reg"]
        if update:
            adv.backward()
            g1 = grad(opts[1])
            if c.clip:
                torch.nn.utils.clip_grad_norm_(m.attacker.parameters(), c.clip, foreach=True)
            opts[1].step()
        else:
            g1 = g0.new_zeros(())
        with torch.no_grad():
            d = torch.stack(
                [
                    v.reshape(())
                    for v in [
                        l1,
                        l2,
                        ca["cau_loss_reg"],
                        l3,
                        a["loss_dis"],
                        a["adv_loss_reg"],
                        ca["node_cau"],
                        ca["edge_cau"],
                        a["node_adv"],
                        a["edge_adv"],
                        g0,
                        g1,
                        g0.new_tensor(float(update)),
                    ]
                ]
            )
            if self.diagnostics is None:
                self.diagnostics = d
            else:
                self.diagnostics.add_(d)
        return obj.detach() + adv.detach()


def build(c):
    if c.method == "AIA":
        return AIA(c)
    return MoleculeBaseline(c)
