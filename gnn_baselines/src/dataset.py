"""Official GOODMotif covariate archives and OGB-BBBP v1, with reversible batched indices."""

import os, torch, hashlib, zipfile, gzip, io, random, functools
import numpy as np
from types import SimpleNamespace as NS
from pathlib import Path
from torch_geometric.data import Data
from torch_geometric.data.storage import GlobalStorage
from .implementations import legacy

BASE = Path(__file__).resolve().parents[1] / "data"
DEVICE = "cpu"
DIGEST = {
    "GOODMotif.zip": legacy.SHA,
    "bbbp.zip": "3efe483a096269cdd81e2a55028d92149a8dfc8262a287e71c929e723d75f13c",
}


def sha(x):
    return hashlib.sha256(x).hexdigest()


def digest(x):
    return sha(x.detach().cpu().contiguous().numpy().tobytes())


@functools.lru_cache(None)
def archive(name):
    b = (BASE / name).read_bytes()
    if sha(b) != DIGEST[name]:
        raise ValueError("Unexpected input digest: " + name)
    return zipfile.ZipFile(io.BytesIO(b))


@functools.lru_cache(None)
def molecule():
    z = archive("bbbp.zip")

    def read(name):
        return np.loadtxt(
            io.BytesIO(gzip.decompress(z.read("bbbp/" + name + ".csv.gz"))),
            delimiter=",",
            dtype=np.int64,
        )

    nodes = read("raw/num-node-list")
    edges = read("raw/num-edge-list")
    x = read("raw/node-feat")
    e = read("raw/edge")
    a = read("raw/edge-feat")
    y = read("raw/graph-label")
    assert x.shape == (nodes.sum(), 9) and len(y) == 2039 and (len(e) == len(a) == edges.sum())
    off = np.r_[0, nodes.cumsum()]
    ef = np.r_[0, edges.cumsum()]
    data = []
    for i, t in enumerate(y):
        p, q = ef[i : i + 2]
        v = e[p:q].T
        assert 0 <= v.min() <= v.max() < nodes[i]
        data.append(
            Data(
                x=torch.from_numpy(x[off[i] : off[i + 1]]),
                y=torch.tensor([t]),
                edge_index=torch.from_numpy(np.stack([v, v[::-1]], axis=-1).reshape(2, -1)),
                edge_attr=torch.from_numpy(np.repeat(a[p:q], 2, axis=0)),
            )
        )
    return (data, nodes, [read("split/scaffold/" + k) for k in ["train", "valid", "test"]])


def split_indices(domain, splitseed):
    import json

    ids = json.loads(Path(__file__).with_name("mol_splits.json").read_text())[
        "BS" if domain == "size" else "BC"
    ]
    parts = [np.asarray(ids[k], dtype=np.int64) for k in ("train", "val", "test")]
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(2039)):
        raise ValueError("Invalid split")
    return parts


class Packed:

    def __init__(self, ns, es, X, E, Y, attr, ids):
        self.n = np.array(ns)
        self.e = np.array(es)
        self.off_n = np.r_[0, self.n.cumsum()]
        self.off_e = np.r_[0, self.e.cumsum()]
        self.ids = ids
        self.size = len(ids)
        assert len(X) == self.n.sum() and E.size(1) == self.e.sum() and (len(Y) == self.size)
        assert not (E[0] == E[1]).any()
        assert (E >= 0).all() and (E < torch.from_numpy(np.repeat(self.n, self.e))[None, :]).all()
        self.X = X.to(DEVICE)
        self.E = E.contiguous().to(DEVICE)
        self.Y = Y.to(DEVICE)
        self.A = None if attr is None else attr.to(DEVICE)
        self.nodes = torch.arange(len(X), device=DEVICE)
        self.edges = torch.arange(E.shape[1], device=DEVICE)
        self.graph = torch.arange(self.size, device=DEVICE)
        self.identity = sha(
            np.array(ids, dtype="<i8").tobytes()
            + self.n.tobytes()
            + self.e.tobytes()
            + E.contiguous().numpy().tobytes()
            + X.numpy().tobytes()
            + Y.numpy().tobytes()
            + (b"" if attr is None else attr.numpy().tobytes())
        )

    def make(self, order, bs, degree=False):
        p = order.numpy()
        n = self.n[p]
        e = self.e[p]
        no = np.r_[0, n.cumsum()]
        eo = np.r_[0, e.cumsum()]
        starts = np.arange(self.size) // bs * bs
        meta = np.stack(
            (p, n, e, self.off_e[p] - eo[:-1], self.off_n[p] - no[:-1], no[:-1] - no[starts])
        )
        idx, ns, es, eg, ng, shift = torch.from_numpy(meta).to(DEVICE).unbind()
        edge_owner = torch.repeat_interleave(self.graph, es, output_size=len(self.edges))
        node_owner = torch.repeat_interleave(self.graph, ns, output_size=len(self.nodes))
        edge_pos = self.edges + eg.index_select(0, edge_owner)
        edge = self.E.index_select(1, edge_pos) + shift.index_select(0, edge_owner)[None, :]
        attr = None if self.A is None else self.A.index_select(0, edge_pos)
        x = (
            self.X
            if attr is None
            else self.X.index_select(0, self.nodes + ng.index_select(0, node_owner))
        )
        membership = node_owner % bs
        labels = self.Y.index_select(0, idx)
        result = []
        for i in range(0, self.size, bs):
            j = min(i + bs, self.size)
            a, b = (no[i], no[j])
            l, r = (eo[i], eo[j])
            ei = edge[:, l:r]
            xx = x[a:b]
            if degree:
                assert attr is None
                xx = xx.new_zeros((len(xx), 1)).index_add_(0, ei[0], xx.new_ones((ei.size(1), 1)))
                if degree == "sqrt":
                    xx = xx.sqrt()
                elif degree == "raw":
                    pass
                elif degree == True:
                    xx = xx.log1p()
                else:
                    raise ValueError(degree)
            result.append(
                NS(
                    x=xx,
                    y=labels[i:j],
                    edge_index=ei,
                    edge_attr=None if attr is None else attr[l:r],
                    batch=membership[a:b],
                    num_graphs=j - i,
                )
            )
        return result


@functools.lru_cache(8)
def load(task, part, splitseed=0):
    assert part in ("train", "val", "test")
    if task in ["MB", "MS"]:
        z = archive("GOODMotif.zip")
        domain = "basis" if task == "MB" else "size"
        with torch.serialization.safe_globals([Data, GlobalStorage]):
            d, s = legacy.read_legacy(
                io.BytesIO(z.read(f"GOODMotif/{domain}/processed/covariate_{part}.pt"))
            )
        assert d.x.shape[1] == 1 and torch.all(d.x == 1)
        return Packed(
            torch.diff(s["x"]).numpy(),
            torch.diff(s["edge_index"]).numpy(),
            d.x.float(),
            d.edge_index.long(),
            d.y.long().view(-1),
            None,
            list(range(len(d.y))),
        )
    assert task in ["BC", "BS"]
    ids = split_indices("size" if task == "BS" else "scaffold", splitseed)[
        ["train", "val", "test"].index(part)
    ]
    gs = [molecule()[0][i] for i in ids]
    return Packed(
        [len(g.x) for g in gs],
        [g.edge_index.shape[1] for g in gs],
        torch.cat([g.x for g in gs]),
        torch.cat([g.edge_index for g in gs], 1),
        torch.cat([g.y for g in gs]).float(),
        torch.cat([g.edge_attr for g in gs]),
        ids.tolist(),
    )
