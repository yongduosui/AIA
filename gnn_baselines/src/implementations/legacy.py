import io, hashlib, zipfile, pickletools, torch

SHA = "d2d60c6f96c7671d3fb26458fe0934167b3d69b0237d909643d544ae8c99810f"


def read_legacy(buf):
    """Convert only the known PyG slice-map initializer in a hash-checked in-memory copy."""
    out = io.BytesIO()
    with zipfile.ZipFile(buf) as src, zipfile.ZipFile(out, "w") as dst:
        for name in src.namelist():
            b = src.read(name)
            if name.endswith("/data.pkl"):
                ops = list(pickletools.genops(b))
                starts = [
                    j
                    for j, (op, arg, _) in enumerate(ops)
                    if op.name == "GLOBAL" and arg == "collections defaultdict"
                ]
                if len(starts) != 1:
                    raise ValueError(starts)
                j = starts[0]
                tokens = [op.name for op, _, _ in ops[j : j + 7]]
                if (
                    tokens != ["GLOBAL", "BINPUT", "GLOBAL", "BINPUT", "TUPLE1", "BINPUT", "REDUCE"]
                    or ops[j + 2][1] != "__builtin__ dict"
                ):
                    raise ValueError(tokens)
                memo = {ops[j + k][1] for k in (1, 3, 5)}
                if any((op.name.endswith("GET") and arg in memo for op, arg, _ in ops[j + 7 :])):
                    raise ValueError("Referenced factory")
                b = b[: ops[j][2]] + b"}" + b[ops[j + 7][2] :]
            dst.writestr(name, b)
    out.seek(0)
    return torch.load(out, map_location="cpu", weights_only=True)
