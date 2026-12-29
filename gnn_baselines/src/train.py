import random, json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch.nn import functional as F
from . import dataset, models
from .implementations.flag import flag
from .evaluate import evaluate, parameters


def opt_for(c, model):
    def opt(params, lr):
        return torch.optim.Adam(
            params,
            lr=lr,
            weight_decay=c.wd,
            fused=c.implementation in ("packed", "global_residual")
            and next(model.parameters()).is_cuda,
        )

    def sched(o):
        if c.sched == "cos":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                o, T_max=c.epochs, eta_min=1e-6 if c.mol else 0.0
            )
        return torch.optim.lr_scheduler.MultiStepLR(o, milestones=[int(c.epochs * 0.75)], gamma=0.1)

    if c.method == "AIA":
        att = list(model.attacker.parameters())
        ids = {id(p) for p in att}
        main = [p for p in model.parameters() if id(p) not in ids]
        opts = [opt(main, c.lr), opt(att, c.attack_lr)]
    else:
        opts = [opt(model.parameters(), c.lr)]
    return opts, [sched(o) for o in opts]


def step(model, c, b, opts, criterion):
    opt = opts[0]
    if c.method == "AIA":
        return model.alternate(b, opts, criterion)
    if c.method == "FLAG":
        shape = (len(b.x), c.hidden if c.mol else 1)
        loss, _ = flag(
            (model, lambda p: model(b, perturb=p)),
            shape,
            b.y,
            NS(step_size=c.step, m=c.m),
            opt,
            b.x.device,
            criterion,
        )
        return loss.detach() * c.m
    opt.zero_grad(set_to_none=True)
    if c.method == "Mix":
        lam = float(np.random.beta(c.mix, c.mix))
        idx = torch.randperm(b.num_graphs, device=b.x.device)
        logits = model(b, mix=(lam, idx))
        loss = lam * criterion(logits, b.y) + (1 - lam) * criterion(logits, b.y[idx])
    else:
        assert c.method == "ERM"
        loss = criterion(model(b), b.y)
    loss.backward()
    opt.step()
    return loss.detach()


def initialize(c, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    model = models.create(c, device)
    opts, sched = opt_for(c, model)
    return model, opts, sched


def train_step(model, c, b, opts):
    loss = step(model, c, b, opts, F.binary_cross_entropy_with_logits if c.mol else F.cross_entropy)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    return loss


def sample_order(c, n, rng):
    # Recreate the CPU iterator seed consumed by the loader, without loading test data.
    if c.implementation in ("official_motif", "pyg_gcn2", "degree_loader", "molecule_loader"):
        torch.empty((), dtype=torch.int64).random_()
        seed = int(torch.empty((), dtype=torch.int64).random_().item())
        return torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    if c.implementation == "ordered_loader":
        torch.empty((), dtype=torch.int64).random_()
    return torch.randperm(n, generator=rng)


def training(spec, seed, out, device, smoke=False):
    c = parameters(spec)
    data = dataset.load(c.task, "train")
    model, opts, sched = initialize(c, seed, device)
    rng = torch.Generator().manual_seed(seed)
    if smoke:
        model.train()
        model.epoch = c.warm + 1
        model.diagnostics = None
        batch = data.make(torch.arange(data.size), c.batch, c.degree)[0]
        # Limit the size of an installation check even for large Motif graphs.
        mask = batch.batch < 8
        edges = mask[batch.edge_index[0]]
        b = NS(
            x=batch.x[mask],
            y=batch.y[:8],
            edge_index=batch.edge_index[:, edges],
            batch=batch.batch[mask],
            num_graphs=8,
            edge_attr=None if batch.edge_attr is None else batch.edge_attr[edges],
        )
        loss = train_step(model, c, b, opts)
        model.eval()
        with torch.no_grad():
            pred = model(b)
        if not torch.isfinite(pred).all() or len(pred) != 8:
            raise ValueError("Invalid smoke predictions")
        return {"cell": spec["cell"], "seed": seed, "smoke_loss": float(loss)}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(spec, indent=2))
    va = dataset.load(c.task, "val")
    best = -float("inf")
    path = out / "best.pt"
    with (out / "history.jsonl").open("x") as log:
        for epoch in range(1, c.epochs + 1):
            model.train()
            model.epoch = epoch
            model.diagnostics = None
            order = sample_order(c, data.size, rng)
            loss = torch.zeros((), device=device)
            for b in data.make(order, c.batch, c.degree):
                loss += train_step(model, c, b, opts) * b.num_graphs
            if c.implementation in (
                "ordered_loader",
                "pyg_gcn2",
                "official_motif",
                "degree_loader",
                "molecule_loader",
            ):
                torch.empty((), dtype=torch.int64).random_()
            val, _, _ = evaluate(model, c, va)
            if c.implementation in ("official_motif", "degree_loader", "molecule_loader"):
                torch.empty((), dtype=torch.int64).random_()
            event = dict(
                epoch=epoch,
                validation_percent=val,
                loss=float(loss / data.size),
                lr=[o.param_groups[0]["lr"] for o in opts],
            )
            if epoch > c.after and val > best:
                best = val
                chosen = epoch
                torch.save(
                    {k: v.detach().cpu() for k, v in models.state(c, model).items()},
                    out / "pending.pt",
                )
                (out / "pending.pt").replace(path)
            log.write(json.dumps(event, allow_nan=False) + "\n")
            log.flush()
            print(spec["cell"], seed, epoch, round(val, 4), flush=True)
            for k, sch in enumerate(sched):
                if k == 0 or epoch > c.warm:
                    sch.step()
    if not path.exists():
        raise RuntimeError("No eligible epoch")
    models.restore(c, model, torch.load(path, map_location="cpu", weights_only=True))
    test = dataset.load(c.task, "test")
    value, z, y = evaluate(model, c, test)
    np.savez_compressed(out / "predictions.npz", labels=y, logits=z, sample_ids=test.ids)
    result = dict(cell=spec["cell"], seed=seed, epoch=chosen, validation=best, test_percent=value)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    return result
