"""Owner-site only: attach the immutable per-model receipts, then run v3 field scoring."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from mmb import adaptation, field_metrics
from mmb.io import log, read, save, sha256
from mmb.owner import owner


def bind(base, mark, names, tmp):
    if (
        not base.is_absolute()
        or not mark.is_absolute()
        or not names
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid field inputs")
    proof = read(mark)
    manifest = {}
    tmp.mkdir(exist_ok=False)
    for name in names:
        if not name.replace("_", "").isalnum():
            raise ValueError("model identifier")
        p = base / name
        if p.resolve() != p:
            raise ValueError("unexpected model root")
        entry = proof.get("field/" + name, proof.get(name))
        if not entry:
            raise ValueError("unverified transfer")
        model = dict(
            source=sha256(p / "source/trained.json"), field=sha256(p / "field/predicted.json")
        )
        if any(entry[k] != v for k, v in model.items()):
            raise ValueError("field digest mismatch")
        manifest[name] = model
        (tmp / name).symlink_to(p, target_is_directory=True)
    save(tmp / "transfer.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("proof", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--adapt", action="store_true")
    args = parser.parse_args()
    owner()
    tmp = Path(os.environ["TMPDIR"]) / "views"
    dest = Path(os.environ["MMB_OUT"])
    models = Path(os.environ["MMB_Y"]) / "models/marine-mammal-bench/runs" / os.environ["MMB_JOB"]
    manifest = bind(args.base, args.proof, args.names, tmp)
    save(dest / "transfer.json", manifest)
    field_metrics.run(args.roles, tmp, dest / "scored", "A")
    modes = ["A"]
    if args.adapt:
        root = dest / "nested"
        root.mkdir()
        adaptation.run(
            SimpleNamespace(
                threads=int(os.environ["MMB_CPU"]),
                roles=args.roles,
                base=tmp,
                out=root,
                checkpoints=models,
                models=args.names,
                device="cpu",
                pack=6,
                probe=False,
            )
        )
        for mode in ("B", "C"):
            field_metrics.run(args.roles, tmp, dest / "scored", mode, root)
            modes.append(mode)
    receipts = {m: sha256(dest / f"scored/internal_{m}.json") for m in modes}
    save(
        dest / "checked.json",
        dict(
            internal_only=True,
            source=sha256(args.proof),
            models=args.names,
            receipts=receipts,
            cohort=sha256(args.roles / "roles.json"),
            binding=sha256(dest / "transfer.json"),
        ),
    )
    log("site_scored", modes=modes, models=args.names, errors=0)


if __name__ == "__main__":
    main()
