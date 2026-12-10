"""How the window states are drawn, and what the run learned about them.

The state of the openings is the number of open windows, 0 to 6. Which windows are open is a draw among
the combinations with that count, because the count is what the CO2 budget and the ventilation depend on,
while the probes still identify each window to the network.

* Base: every window is shut independently, so the count is binomial and the extremes are rare; a full
  room (more people than the threshold) is then forced fully shut with ``hot_all_closed_probability``,
  because that case is the one of interest and it happens by chance only 0.4 % of the time.
* Fine-tune: the count is drawn from the inverse frequency of what the base stage saw in the same people
  bucket, so an under-represented count is sampled more often. The hot rule still applies.

Counts are per (people bucket, open windows) and go to ``sampling_histogram.csv``, one block per snapshot.
With a curriculum the ``stage`` label is ``<stage>/<case>`` (``base/sealed_co2``), and the fine-tune reads
one table per case: a state that is rare inside a short stage must not be weighted by how often the whole
base run saw it.
"""

import csv
import os
from typing import Dict, Optional, Tuple

import torch


class WindowSampling:
    """The window-state sampler of one stage."""

    def __init__(
        self,
        num_windows: int,
        closed_probability: float,
        hot_threshold: int,
        hot_all_closed_probability: float,
        bucket_width: int = 10,
        fine_tune_cap: float = 10.0,
    ) -> None:
        if not 0.0 <= closed_probability <= 1.0:
            raise ValueError(f"closed_probability={closed_probability} is not a probability")
        if not 0.0 <= hot_all_closed_probability <= 1.0:
            raise ValueError(
                f"hot_all_closed_probability={hot_all_closed_probability} is not a probability"
            )
        if bucket_width <= 0:
            raise ValueError(f"bucket_width={bucket_width} must be positive")
        if num_windows < 1:
            raise ValueError(f"num_windows={num_windows} must be at least 1")
        self.num_windows = num_windows
        self.closed_probability = closed_probability
        self.hot_threshold = hot_threshold
        self.hot_all_closed_probability = hot_all_closed_probability
        self.bucket_width = bucket_width
        self.fine_tune_cap = fine_tune_cap

    def open_windows(self, flags: torch.Tensor) -> torch.Tensor:
        """(n, w) closed flags -> (n,) how many windows are open."""
        return (flags == 0).to(torch.int64).sum(dim=1)

    def _subset(self, open_counts: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Open flags (n, w) with exactly ``open_counts`` set per row, chosen uniformly."""
        scores = torch.rand((open_counts.shape[0], self.num_windows), device=device)
        order = scores.argsort(dim=1)
        ranks = torch.empty_like(order)
        ranks.scatter_(
            1, order, torch.arange(self.num_windows, device=device).expand_as(order)
        )
        return (ranks < open_counts.unsqueeze(1)).to(torch.float32)

    def draw(self, people: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Closed flags (n, w) for each case, with the hot rule applied.

        ``weights`` is ``(buckets, num_windows + 1)`` of probabilities over the number of open windows.
        Without it every window is drawn independently at ``closed_probability``; with it the count is
        drawn per bucket and the open windows are chosen uniformly among the combinations with that
        count.
        """
        n_points = people.shape[0]
        device = people.device
        if weights is None:
            flags = torch.bernoulli(
                torch.full(
                    (n_points, self.num_windows), self.closed_probability, device=device
                )
            )
        else:
            weights = weights.to(people.device)
            bucket = torch.clamp(
                people.squeeze(1).to(torch.int64) // self.bucket_width,
                max=weights.shape[0] - 1,
            )
            counts = torch.multinomial(weights[bucket], 1).squeeze(1)
            flags = 1.0 - self._subset(counts, device)
        hot = (people > self.hot_threshold).to(torch.float32)
        forced = torch.bernoulli(hot * self.hot_all_closed_probability)
        return torch.maximum(flags, forced)

    def describe(self) -> Dict[str, float]:
        """The settings, for the checkpoint, so a run can be reproduced."""
        return {
            "closed_probability": self.closed_probability,
            "hot_people_threshold": float(self.hot_threshold),
            "hot_all_closed_probability": self.hot_all_closed_probability,
            "bucket_width": float(self.bucket_width),
            "fine_tune_cap": self.fine_tune_cap,
        }

    def weights_from_file(self, path: str, stage: str) -> Optional[torch.Tensor]:
        """The inverse-frequency weights of a finished stage, or None when there is no histogram."""
        if not os.path.exists(path):
            return None
        histogram = WindowHistogram.read_csv(path, stage=stage)
        if not histogram.counts:
            return None
        return histogram.weights(num_states=self.num_windows + 1, cap=self.fine_tune_cap)


class WindowHistogram:
    """Counts of (people bucket, number of open windows) for one stage."""

    def __init__(self, bucket_width: int) -> None:
        self.bucket_width = bucket_width
        self.counts: Dict[Tuple[int, int], int] = {}

    def record(self, people: torch.Tensor, flags: torch.Tensor) -> None:
        """Add one batch to the counts."""
        buckets = (people.squeeze(1).to(torch.int64) // self.bucket_width).tolist()
        open_counts = (flags == 0).to(torch.int64).sum(dim=1).tolist()
        for bucket, open_count in zip(buckets, open_counts):
            key = (int(bucket), int(open_count))
            self.counts[key] = self.counts.get(key, 0) + 1

    def weights(self, num_states: int, cap: float) -> torch.Tensor:
        """``(buckets, num_states)`` probabilities: inverse frequency, capped, normalised per row.

        A state the stage never saw gets the smallest weight, so it is explored rather than impossible.
        """
        rows = max((key[0] for key in self.counts), default=0) + 1
        table = torch.zeros((rows, num_states), dtype=torch.float64)
        for (bucket, state), count in self.counts.items():
            if 0 <= state < num_states:
                table[bucket, state] = 1.0 / (count + 1.0)
        floor = table[table > 0].min()
        table = torch.clamp(table, max=float(floor) * cap)
        table[table == 0.0] = float(floor)
        return (table / table.sum(dim=1, keepdim=True)).to(torch.float32)

    def write_csv(self, path: str, iteration: int, stage: str) -> None:
        """Append one block: the cumulative counts of this stage at this iteration."""
        total = max(sum(self.counts.values()), 1)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(
                    ["stage", "iteration", "people_bucket", "open_windows", "count", "proportion"]
                )
            for (bucket, state), count in sorted(self.counts.items()):
                writer.writerow(
                    [stage, iteration, bucket, state, count, f"{count / total:.6f}"]
                )

    @staticmethod
    def stages_in_file(path: str) -> list:
        """The distinct ``stage`` labels a histogram file carries, in first-seen order."""
        seen: list = []
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                label = str(row.get("stage") or "")
                if label and label not in seen:
                    seen.append(label)
        return seen

    @classmethod
    def weights_by_stage(
        cls, path: str, num_states: int, cap: float
    ) -> Dict[str, torch.Tensor]:
        """One weight table per ``base/<case>`` label, keyed by the case name.

        A stepped ladder visits a handful of discrete states per stage, so a single table over the whole
        base stage hides exactly what it is for: that "six windows open" is rare in the speed stage and
        common in the full stage. Keying by the case keeps each stage's weighting honest.
        """
        tables: Dict[str, torch.Tensor] = {}
        for label in cls.stages_in_file(path):
            if not label.startswith("base/"):
                continue
            case = label.split("/", 1)[1]
            table = cls.read_csv(path, stage=label)
            if table.counts:
                tables[case] = table.weights(num_states, cap)
        return tables

    @classmethod
    def read_csv(cls, path: str, stage: str) -> "WindowHistogram":
        """The last block that a stage wrote."""
        histogram = cls(bucket_width=1)
        last_iteration = None
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["stage"] != stage:
                    continue
                iteration = int(row["iteration"])
                if last_iteration is None or iteration > last_iteration:
                    histogram.counts = {}
                    last_iteration = iteration
                if iteration == last_iteration:
                    histogram.counts[
                        (int(row["people_bucket"]), int(row["open_windows"]))
                    ] = int(row["count"])
        return histogram


class SealedSampling:
    """Whether the room is sealed this case.

    A sealed room has both doors at zero speed and therefore every window shut: an inflow with no
    outlet is not a state the room can be in. The base stage draws the state at
    ``sealed_probability``; the fine-tune draws it from the inverse-frequency weights of the base
    histogram, so a state the base stage under-sampled is drawn more often.
    """

    def __init__(
        self, probability: float, bucket_width: int = 10, fine_tune_cap: float = 10.0
    ) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"sealed probability={probability} is not a probability")
        if bucket_width <= 0:
            raise ValueError(f"bucket_width={bucket_width} must be positive")
        self.probability = probability
        self.bucket_width = bucket_width
        self.fine_tune_cap = fine_tune_cap

    def draw(
        self, people: torch.Tensor, weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """(n, 1) of 1.0 for a sealed case, 0.0 for an open one."""
        if weights is None:
            probability = torch.full(
                (people.shape[0], 1), self.probability, device=people.device
            )
        else:
            weights = weights.to(people.device)
            bucket = torch.clamp(
                people.squeeze(1).to(torch.int64) // self.bucket_width,
                max=weights.shape[0] - 1,
            )
            probability = weights[bucket, 1:2]
        return torch.bernoulli(probability)

    def describe(self) -> Dict[str, float]:
        """The settings, for the checkpoint, so a run can be reproduced."""
        return {
            "sealed_probability": self.probability,
            "bucket_width": float(self.bucket_width),
            "fine_tune_cap": self.fine_tune_cap,
        }

    def weights_from_file(
        self, path: str, stage: str
    ) -> Optional[torch.Tensor]:
        """The inverse-frequency weights of a finished stage, or None when there is no histogram."""
        if not os.path.exists(path):
            return None
        histogram = SealedHistogram.read_csv(path, stage=stage)
        if not histogram.counts:
            return None
        return histogram.weights(cap=self.fine_tune_cap)


class SealedHistogram:
    """Counts of (people bucket, sealed) for one stage."""

    def __init__(self, bucket_width: int) -> None:
        self.bucket_width = bucket_width
        self.counts: Dict[Tuple[int, int], int] = {}

    def record(self, people: torch.Tensor, sealed: torch.Tensor) -> None:
        """Add one batch to the counts."""
        buckets = (people.squeeze(1).to(torch.int64) // self.bucket_width).tolist()
        states = sealed.squeeze(1).to(torch.int64).tolist()
        for bucket, state in zip(buckets, states):
            key = (int(bucket), int(state))
            self.counts[key] = self.counts.get(key, 0) + 1

    def weights(self, cap: float) -> torch.Tensor:
        """(buckets, 2) probabilities over {open, sealed}: inverse frequency, capped, normalised."""
        rows = max((key[0] for key in self.counts), default=0) + 1
        table = torch.zeros((rows, 2), dtype=torch.float64)
        for (bucket, state), count in self.counts.items():
            if 0 <= state < 2:
                table[bucket, state] = 1.0 / (count + 1.0)
        floor = table[table > 0].min()
        table = torch.clamp(table, max=float(floor) * cap)
        table[table == 0.0] = float(floor)
        return (table / table.sum(dim=1, keepdim=True)).to(torch.float32)

    def write_csv(self, path: str, iteration: int, stage: str) -> None:
        """Append one block: the cumulative counts of this stage at this iteration."""
        total = max(sum(self.counts.values()), 1)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(
                    [
                        "stage",
                        "iteration",
                        "people_bucket",
                        "sealed",
                        "count",
                        "proportion",
                    ]
                )
            for (bucket, state), count in sorted(self.counts.items()):
                writer.writerow(
                    [stage, iteration, bucket, state, count, f"{count / total:.6f}"]
                )

    @classmethod
    def read_csv(cls, path: str, stage: str) -> "SealedHistogram":
        """The last block that a stage wrote."""
        histogram = cls(bucket_width=1)
        last_iteration = None
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["stage"] != stage:
                    continue
                iteration = int(row["iteration"])
                if last_iteration is None or iteration > last_iteration:
                    histogram.counts = {}
                    last_iteration = iteration
                if iteration == last_iteration:
                    histogram.counts[
                        (int(row["people_bucket"]), int(row["sealed"]))
                    ] = int(row["count"])
        return histogram
