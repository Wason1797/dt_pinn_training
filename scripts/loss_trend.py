"""Bucket a run's loss_history.csv and compare one window of it against another.

Answers "is this still descending?" without reading the log by eye. The columns are the *raw*
(unweighted) terms, which stay comparable across runs and across weights, plus the lr so a stage
boundary is visible in the same table.

    python scripts/loss_trend.py outputs/2026-11-30/parametric_openings_tanh_L6_W512 \
        --window 500 --since 24000 --compare 22000:24000
"""

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

COLUMNS = ("raw_sum", "raw_phy", "raw_ic", "raw_walls", "raw_windows", "raw_doors", "raw_sealed")
HEADERS = ("sum", "phy", "ic", "walls", "windows", "doors", "sealed")


@dataclass(frozen=True)
class Row:
    """One logged iteration: the index, the raw terms and the lr it trained at."""

    iteration: int
    values: Dict[str, float]

    @property
    def lr(self) -> float:
        return self.values["lr"]


def read_history(path: str) -> List[Row]:
    """The loss rows as numbers, in file order. A run directory finds its own CSV."""
    if os.path.isdir(path):
        path = os.path.join(path, "loss_history.csv")
    if not os.path.exists(path):
        raise SystemExit(f"no loss history at {path}")

    rows: List[Row] = []
    with open(path, newline="") as handle:
        for raw in csv.DictReader(handle):
            try:
                iteration = int(float(raw.get("iter") or ""))
            except ValueError:
                continue
            values: Dict[str, float] = {}
            for column in COLUMNS + ("lr",):
                try:
                    values[column] = float(raw.get(column) or 0.0)
                except ValueError:
                    values[column] = 0.0
            rows.append(Row(iteration=iteration, values=values))
    if not rows:
        raise SystemExit(f"{path} holds no usable rows")
    return rows


def merge_histories(paths: List[str]) -> List[Row]:
    """One timeline from several runs, each later file taking over from its own first iteration.

    A resumed stage writes a fresh CSV that starts at the checkpoint's iteration, while the run it
    resumed from may keep logging past that point - so the ranges overlap and a plain union would
    interleave two trainings and average their lr. The later path therefore wins from its first
    iteration onward, and the earlier file contributes only what came before it.
    """
    timelines = []
    for path in paths:
        rows = read_history(path)
        timelines.append(rows)
        print(f"  {path}: {len(rows)} rows, iterations {rows[0].iteration}..{rows[-1].iteration}")

    merged: Dict[int, Row] = {}
    for index, rows in enumerate(timelines):
        limit = timelines[index + 1][0].iteration if index + 1 < len(timelines) else None
        kept = [row for row in rows if limit is None or row.iteration < limit]
        if limit is not None and len(kept) < len(rows):
            print(
                f"    superseded {len(rows) - len(kept)} rows at or after iteration {limit} "
                f"by the next source"
            )
        for row in kept:
            merged[row.iteration] = row
    return [merged[iteration] for iteration in sorted(merged)]


def mean_of(rows: List[Row], column: str) -> float:
    return sum(row.values[column] for row in rows) / len(rows) if rows else float("nan")


def parse_window(text: str) -> Tuple[int, int]:
    try:
        low, high = (int(part) for part in text.replace("-", ":", 1).split(":", 1))
    except ValueError as exc:
        raise SystemExit(f"--compare takes LO:HI, got {text!r}") from exc
    return low, high


def select(rows: List[Row], since: Optional[int], until: Optional[int]) -> List[Row]:
    return [
        row
        for row in rows
        if (since is None or row.iteration >= since) and (until is None or row.iteration < until)
    ]


def print_table(rows: List[Row], window: int) -> None:
    print(f"{'iterations':>15}" + "".join(f"{name:>9}" for name in HEADERS) + f"{'lr':>10}{'n':>5}")
    start = rows[0].iteration
    for low in range(start, rows[-1].iteration + 1, window):
        bucket = [row for row in rows if low <= row.iteration < low + window]
        if not bucket:
            continue
        cells = "".join(f"{mean_of(bucket, column):>9.4f}" for column in COLUMNS)
        print(f"{low:>7}-{low + window - 1:<7}" + cells + f"{mean_of(bucket, 'lr'):>10.1e}{len(bucket):>5}")


def print_comparison(
    rows: List[Row], reference: Tuple[int, int], subject: Tuple[int, int]
) -> None:
    before = select(rows, reference[0], reference[1])
    after = select(rows, subject[0], subject[1])
    if not before or not after:
        print("\n(a comparison window holds no rows; nothing to compare)")
        return

    print(f"\n{'':>24}" + "".join(f"{name:>9}" for name in HEADERS))
    print(
        f"{'reference ' + str(reference[0]) + '-' + str(reference[1] - 1):>24}"
        + "".join(f"{mean_of(before, column):>9.4f}" for column in COLUMNS)
    )
    print(
        f"{'subject ' + str(subject[0]) + '-' + str(subject[1] - 1):>24}"
        + "".join(f"{mean_of(after, column):>9.4f}" for column in COLUMNS)
    )
    print(
        f"{'change':>24}"
        + "".join(f"{mean_of(after, column) - mean_of(before, column):>+9.4f}" for column in COLUMNS)
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", help="run directories or loss_history.csv paths, oldest first")
    parser.add_argument("--window", type=int, default=500, help="iterations per printed row (500)")
    parser.add_argument("--since", type=int, default=None, help="first iteration to print")
    parser.add_argument("--until", type=int, default=None, help="stop before this iteration")
    parser.add_argument(
        "--compare",
        metavar="LO:HI",
        default=None,
        help="reference window; the selected range is compared against it, e.g. 22000:24000",
    )
    args = parser.parse_args()

    print("sources:")
    rows = merge_histories(args.runs)
    selected = select(rows, args.since, args.until)
    if not selected:
        raise SystemExit("the selected range holds no rows")
    print(
        f"\n{len(rows)} rows, iterations {rows[0].iteration}..{rows[-1].iteration}; "
        f"showing {selected[0].iteration}..{selected[-1].iteration} "
        f"in {args.window}-iteration buckets\n"
    )
    print_table(selected, args.window)

    if args.compare:
        reference = parse_window(args.compare)
        subject = (
            args.since if args.since is not None else selected[0].iteration,
            (args.until if args.until is not None else selected[-1].iteration + 1),
        )
        print_comparison(rows, reference, subject)
    return 0


if __name__ == "__main__":
    sys.exit(main())
