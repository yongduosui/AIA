"""Inference on a fixed split. Accuracy and ROC-AUC are expressed as percentages."""

from types import SimpleNamespace as NS
import numpy as np
import torch


def parameters(spec):
    base = dict(mol=spec["cell"].startswith("B"), warm=0, clip=0, ogb_root=False, renorm=True)
    base.update(spec["parameters"])
    return NS(**base, implementation=spec["implementation"])


def batch_size(c):
    return c.batch if c.implementation not in ("packed", "global_residual") else 256


def scores(y, z):
    y = y.flatten().cpu().numpy()
    z = z.cpu().numpy()
    if len(y) != len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid predictions")
    if z.ndim == 2 and z.shape[1] == 3:
        return 100 * int((z.argmax(axis=1) == y).sum()) / len(y)
    a = z.reshape(-1)
    d = a[y == 1, None] - a[y == 0]
    return 100 * (int((d > 0).sum()) + 0.5 * int((d == 0).sum())) / d.size


@torch.no_grad()
def evaluate(model, c, data):
    model.eval()
    chunks = data.make(torch.arange(data.size), batch_size(c), c.degree)
    z = torch.cat([model(b) for b in chunks]).cpu()
    y = data.Y.flatten().cpu()
    return scores(y, z), z.numpy(), y.numpy()
