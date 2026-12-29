import torch
from .implementations import anchor, extensions
from .implementations.baseline import MotifBaseline
from .implementations.pyg_gcn2 import Net


def backbone(c):
    if c.implementation != "global_residual":
        return extensions.build(c)
    base = MotifBaseline(c)
    m = extensions.build(c)
    core = m.core
    core.graph_front = anchor.Block(c, True)
    core.graph_backs = anchor.Block(c, False, offset=2)
    core.graph_front.encode.load_state_dict(base.project.state_dict())
    core.predictor.load_state_dict(base.head.state_dict())
    for i, part in enumerate([core.graph_front, core.graph_backs]):
        for j, (op, n) in enumerate(zip(part.layers, part.norms)):
            op.op.load_state_dict(base.layers[i * 2 + j].state_dict())
            n.load_state_dict(base.norms[i * 2 + j].state_dict())
    m.separate = (core.graph_front, core.graph_backs, core.causaler, core.predictor)
    return m


def make(c):
    if c.implementation == "pyg_gcn2":
        return Net(c)
    if c.method != "AIA":
        return extensions.build(c) if c.mol else MotifBaseline(c)
    m = backbone(c)
    if hasattr(c, "mask_drop"):
        for subnetwork in [m.core.causaler, m.core.attacker]:
            for layer in subnetwork.modules():
                if isinstance(layer, torch.nn.Dropout):
                    layer.p = float(c.mask_drop)
    if c.pool == "max":
        from torch_geometric.nn import global_max_pool

        m.core.pool = global_max_pool
    if c.pool == "sqrt":
        from torch_geometric.nn import global_add_pool

        def root_pool(x, batch, size=None):
            n = global_add_pool(x.new_ones((len(x), 1)), batch, size=size)
            return global_add_pool(x, batch, size=size) / n.clamp_min(1).sqrt()

        m.core.pool = root_pool
    return m


from torch import nn
from torch.nn import functional as F


class CausalBN(nn.BatchNorm1d):
    # forward_advcausal calls the SAME predictor tail twice, in causal, combined order.
    # forward_attack and evaluation use eval mode for that tail.
    second = False

    def forward(self, x):
        if self.training:
            self.second = not self.second
            if not self.second:
                return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        else:
            assert not self.second
        return super().forward(x)


def causal(module):
    for k, a in module.named_children():
        if isinstance(a, nn.BatchNorm1d):
            b = CausalBN(a.num_features)
            b.load_state_dict(a.state_dict())
            setattr(module, k, b)
        else:
            causal(a)


def create(c, device):
    model = make(c)
    if getattr(c, "tail", None) == "causal":
        causal(model.core.graph_backs)
    model = model.to(device)
    if c.implementation == "molecule_loader":

        def init(layer):
            if hasattr(layer, "weight") and (
                "Conv" in layer.__class__.__name__ or "Linear" in layer.__class__.__name__
            ):
                nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in")
                if getattr(layer, "bias", None) is not None:
                    nn.init.zeros_(layer.bias)

        model.apply(init)
    if c.implementation == "flag_loader" and c.mol:
        model.apply(extensions.kaiming)
    return model


def checkpoint_module(c, model):
    if c.implementation == "official_motif" or (
        c.implementation == "molecule_loader" and c.method == "AIA"
    ):
        return model.core
    return model


def state(c, model):
    return checkpoint_module(c, model).state_dict()


def restore(c, model, weights):
    checkpoint_module(c, model).load_state_dict(weights, strict=True)
