"""Select a saved rank-0 NHT checkpoint, including during training."""

import argparse
from pathlib import Path
import re
import sys
from zipfile import is_zipfile


def select_checkpoint(run, update=None):
    if update is not None:
        path = run / "ckpts" / f"ckpt_{update - 1}_rank0.pt"
        if not path.is_file() or not is_zipfile(path):
            raise ValueError(f"No complete checkpoint for update {update}: {path}")
        return update, path
    choices = []
    for path in (run / "ckpts").glob("ckpt_*_rank0.pt"):
        match = re.fullmatch(r"ckpt_([0-9]+)_rank0\.pt", path.name)
        if match:
            choices.append((int(match[1]) + 1, path))
    for step, path in sorted(choices, reverse=True):
        if is_zipfile(path):
            return step, path
        print(f"Skipping incomplete checkpoint: {path}", file=sys.stderr)
    raise ValueError(f"No complete rank-0 NHT checkpoint in {run / 'ckpts'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, help="Training run containing ckpts/")
    args = ap.parse_args()
    try:
        step, checkpoint = select_checkpoint(args.run.expanduser().resolve())
    except ValueError as exc:
        ap.exit(1, f"{exc}\n")
    print(f"Opening saved update {step:,}", file=sys.stderr)
    print(checkpoint)
