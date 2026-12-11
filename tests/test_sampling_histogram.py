"""Per-curriculum-stage weights: one table per ``base/<case>`` label."""

from training.old_protocols.openings_sampling import WindowHistogram

HEADER = "stage,iteration,people_bucket,open_windows,count,proportion\n"


def _write(path, rows) -> None:
    path.write_text(
        HEADER
        + "".join(
            f"{stage},{iteration},{bucket},{state},{count},0.0\n"
            for stage, iteration, bucket, state, count in rows
        ),
        encoding="utf-8",
    )


def test_weights_are_computed_per_curriculum_stage(tmp_path):
    path = tmp_path / "sampling_histogram.csv"
    _write(
        path,
        [
            ("base/sealed_co2", 0, 0, 0, 5),
            ("base/sealed_co2", 0, 0, 1, 1),
            ("base/open_speed", 0, 0, 0, 1),
            ("base/open_speed", 0, 0, 6, 5),
            ("fine-tune/full", 0, 0, 0, 3),
        ],
    )
    tables = WindowHistogram.weights_by_stage(str(path), num_states=7, cap=10.0)
    assert set(tables) == {"sealed_co2", "open_speed"}
    # Inverse frequency inside the stage: the state the stage saw once outweighs the one it saw five times.
    # One row: people bucket 0. The columns are the open-window states.
    assert float(tables["sealed_co2"][0, 1]) > float(tables["sealed_co2"][0, 0])
    # ... and the same rule the other way round: in the speed stage, zero open windows is the rare state.
    assert float(tables["open_speed"][0, 0]) > float(tables["open_speed"][0, 6])


def test_stages_in_file_lists_each_label_once(tmp_path):
    path = tmp_path / "sampling_histogram.csv"
    _write(
        path, [("base/a", 0, 0, 0, 1), ("base/a", 1, 0, 0, 2), ("base/b", 0, 0, 0, 1)]
    )
    assert WindowHistogram.stages_in_file(str(path)) == ["base/a", "base/b"]
