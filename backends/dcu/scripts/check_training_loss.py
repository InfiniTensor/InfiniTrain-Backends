#!/usr/bin/env python3
DESCRIPTION = (
    """Check the complete cross-entropy trace from a DCU language model example."""
)

import argparse
import math
from pathlib import Path
import re

STEP = re.compile(r"\bstep\s+(\d+)/(\d+)\s*\|\s*train loss\b([^|]*)", re.I)


def summarize_log(path, first, last):
    losses = {}
    unexpected = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for match in STEP.finditer(line):
                step, total = int(match[1]), int(match[2])
                raw = match[3].strip()
                try:
                    loss = float(raw)
                except ValueError:
                    loss = math.nan
                if (
                    total != last
                    or not first <= step <= last
                    or not math.isfinite(loss)
                    or loss < 0
                    or step in losses
                ):
                    unexpected.append(
                        {"step": step, "declared_steps": total, "loss": raw}
                    )
                losses[step] = loss if math.isfinite(loss) else None
    missing = sorted(set(range(first, last + 1)) - set(losses))
    return {"losses": losses, "missing_steps": missing, "unexpected": unexpected[:20]}


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", required=True, type=int)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    trace = summarize_log(args.log, 1, args.steps)
    if trace["missing_steps"] or trace["unexpected"]:
        parser.error(
            f"invalid training loss in {args.log}: missing steps {trace['missing_steps']}, "
            f"unexpected entries {trace['unexpected']}"
        )


if __name__ == "__main__":
    main()
