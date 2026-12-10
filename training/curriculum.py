"""An ordered ladder of cases, so the network meets one axis of variation at a time.

Family 11 draws every case uniformly: each interior point gets its own CO2 level, its own temperature,
its own people, its own window speeds, and a sealed room 10 % of the time. The measured room does not
look like that. It sits at a base level most of the day, climbs to a maximum when the room fills, and the
CO2 climbs with the people while the temperature climbs more slowly and the humidity more slowly still.

This module is the schedule, not the sampler. It answers one question per iteration - which case is this,
how far into it are we, which step of the walk - and the trainer turns the answer into tensors with the
ranges it already has. The ladder is pure data, so it is unit-tested without a model, a GPU or a database.
Levels are quantised to `steps` per stage: the room does not fill smoothly either, and a stepped ladder
gives each level enough iterations to be learned before the next one starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import torch

#: The knobs a stage may walk. Each maps onto a range the trainer already configures.
KNOBS = ("co2", "temperature", "humidity", "people", "window_speed", "door_speed")

#: The shipped ladder. Fractions sum to 1.0; the sealed case is 2 % because it is trivial; the last third
#: is the measured distribution, so a served model has still seen the room's real shape.
DEFAULT_STAGES: tuple[dict[str, Any], ...] = (
    # No source and no flow is a constant field: short, and only so the walls and the pressure boundary
    # are met before anything moves.
    {
        "name": "sealed_still",
        "fraction": 0.02,
        "sealed": True,
        "walk": {},
        "rest": 0.0,
        "steps": 1,
    },
    # Each walk is driven by the source that produces it: people make the CO2, the sensible heat and the
    # vapour, so a stage that raises a reading also raises the occupancy.
    {
        "name": "sealed_co2",
        "fraction": 0.10,
        "sealed": True,
        "walk": {"co2": (0.0, 1.0), "people": (0.0, 1.0)},
        "rest": 0.0,
        "steps": 4,
    },
    {
        "name": "sealed_temperature",
        "fraction": 0.08,
        "sealed": True,
        "walk": {"temperature": (0.0, 1.0), "co2": (1.0, 1.0), "people": (1.0, 1.0)},
        "rest": 0.0,
        "steps": 4,
    },
    {
        "name": "sealed_humidity",
        "fraction": 0.08,
        "sealed": True,
        "walk": {
            "humidity": (0.0, 1.0),
            "co2": (1.0, 1.0),
            "temperature": (1.0, 1.0),
            "people": (1.0, 1.0),
        },
        "rest": 0.0,
        "steps": 4,
    },
    {
        "name": "sealed_hot",
        "fraction": 0.06,
        "sealed": True,
        "walk": {},
        "rest": 1.0,
        "steps": 1,
    },
    {
        "name": "open_still",
        "fraction": 0.07,
        "sealed": False,
        "walk": {},
        "rest": 0.0,
        "steps": 1,
    },
    {
        "name": "open_speed",
        "fraction": 0.12,
        "sealed": False,
        # Only the windows: a room is incompressible, so the door speed is derived from what each case
        # admits (`tie_openings`), and walking it separately would ask for two independent answers.
        "walk": {"window_speed": (0.0, 1.0)},
        "rest": 0.0,
        "steps": 4,
    },
    {
        "name": "open_people",
        "fraction": 0.14,
        "sealed": False,
        "walk": {"people": (0.0, 1.0), "window_speed": (0.5, 0.5)},
        "rest": 0.0,
        "steps": 4,
    },
    {
        "name": "full",
        "fraction": 0.33,
        "sealed": False,
        "walk": {},
        "rest": 0.0,
        "uniform": True,
    },
)


@dataclass(frozen=True)
class Case:
    """One iteration's case: which stage, how far into it, and the quantised level of every knob.

    ``levels`` is 0..1 per knob and means "where in the configured range", never a physical value: the
    trainer owns the ranges, this module owns the order. ``uniform`` asks the trainer for the old draw,
    which is what the ``full`` stage does.
    """

    name: str
    progress: float
    sealed: bool
    levels: Mapping[str, float] = field(default_factory=dict)
    uniform: bool = False
    step: int = 0
    steps: int = 1

    def level(self, knob: str) -> float:
        return float(self.levels.get(knob, 0.0))

    def describe(self) -> str:
        shown = ", ".join(
            f"{knob}={self.levels[knob]:.2f}" for knob in KNOBS if knob in self.levels
        )
        head = f"{self.name} step {self.step}/{self.steps}{' sealed' if self.sealed else ''}"
        return head + (f" ({shown})" if shown else "")


def validate_stages(
    stages: Iterable[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Refuse a ladder that cannot be walked: no stages, an unknown knob, more than a full budget."""
    stages = tuple(stages)
    if not stages:
        raise ValueError("a curriculum needs at least one stage")
    total = 0.0
    for stage in stages:
        name = str(stage.get("name") or "")
        if not name:
            raise ValueError(f"every curriculum stage needs a name, got {stage!r}")
        fraction = float(stage.get("fraction", 0.0))
        if fraction < 0.0:
            raise ValueError(f"stage {name!r} has fraction {fraction}")
        if int(stage.get("steps", 1)) < 1:
            raise ValueError(f"stage {name!r} has steps < 1")
        total += fraction
        for knob, walk in dict(stage.get("walk") or {}).items():
            if knob not in KNOBS:
                raise ValueError(
                    f"stage {name!r} walks {knob!r}; known knobs are {KNOBS}"
                )
            low, high = (float(value) for value in walk)
            if not 0.0 <= low <= 1.0 or not 0.0 <= high <= 1.0:
                raise ValueError(
                    f"stage {name!r} walks {knob!r} outside 0..1: {walk!r}"
                )
    if total > 1.0 + 1e-9:
        raise ValueError(f"curriculum fractions sum to {total}, greater than 1")
    return stages


def case_at(
    iteration: int, total_iters: int, stages: Sequence[Mapping[str, Any]] | None = None
) -> Case:
    """The case for one iteration: the stage by cumulative fraction, the step inside it."""
    stages = validate_stages(DEFAULT_STAGES if stages is None else stages)
    total_iters = max(int(total_iters), 1)
    iteration = min(max(int(iteration), 0), total_iters - 1)
    position = iteration / total_iters

    start = 0.0
    for stage in stages:
        end = start + float(stage.get("fraction", 0.0))
        if position < end or stage is stages[-1]:
            span = max(end - start, 1e-12)
            progress = min(max((position - start) / span, 0.0), 1.0)
            steps = max(int(stage.get("steps", 1)), 1)
            step = min(int(progress * steps), steps - 1) if steps > 1 else 0
            quantised = step / (steps - 1) if steps > 1 else progress
            levels: dict[str, float] = {
                knob: float(stage.get("rest", 0.0)) for knob in KNOBS
            }
            for knob, walk in dict(stage.get("walk") or {}).items():
                low, high = (float(value) for value in walk)
                levels[knob] = low + (high - low) * quantised
            return Case(
                name=str(stage.get("name") or ""),
                progress=progress,
                sealed=bool(stage.get("sealed", False)),
                levels=levels,
                uniform=bool(stage.get("uniform", False)),
                step=step,
                steps=steps,
            )
        start = end
    raise AssertionError("unreachable: the last stage always matches")


def lerp(level: float, low: float, high: float) -> float:
    """A 0..1 level onto a configured range, clamped: a level is a position, never an extrapolation."""
    return low + (high - low) * min(max(float(level), 0.0), 1.0)


def probe_block(
    level: float,
    low: float,
    high: float,
    spread: float,
    n_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """One shared reading for the whole case, plus the per-probe noise the room actually shows.

    Same structure as ``draw_probe`` in the trainer: one level and nine correlated probes, because a
    uniformly elevated room is what the measured data does and nine independent draws cannot express it.
    """
    shared = torch.full(
        (n_rows, 1), lerp(level, low, high), device=device, dtype=torch.float32
    )
    noise = torch.randn(n_rows, 9, device=device, dtype=torch.float32) * float(spread)
    return (shared + noise).clamp(low, high)
