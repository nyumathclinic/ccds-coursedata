"""Tests for the sections dashboard's withdrawn-student counts."""

from pathlib import Path

import pandas as pd

from coursedata.dataset import sections

HEADER = "Campus ID,Last Name,First Name,Status,Status Notes\n"


def _write_roster(base: Path, date_str: str, stem: str, notes: list[str]) -> None:
    day = base / date_str
    day.mkdir(parents=True, exist_ok=True)
    lines = [f"N{i},Last{i},First{i},Enrolled,{note}\n" for i, note in enumerate(notes)]
    (day / f"{stem}.csv").write_text(HEADER + "".join(lines), encoding="utf-8")


def test_withdrawn_counts_uses_roster_on_or_before_snapshot(tmp_path: Path) -> None:
    _write_roster(tmp_path, "2026-11-01", "MATH-UA_122_001_1268", ["", "Withdrawn"])
    _write_roster(
        tmp_path,
        "2026-11-10",
        "MATH-UA_122_001_1268",
        ["Withdrawn", "Enrolled from Waitlist", " Withdrawn "],
    )
    _write_roster(tmp_path, "2026-11-20", "MATH-UA_122_001_1268", ["Withdrawn"] * 5)
    _write_roster(tmp_path, "2026-11-10", "MATH-UA_122_024_1268", ["", ""])
    # A "latest" folder must be ignored.
    _write_roster(tmp_path, "latest", "MATH-UA_122_001_1268", ["Withdrawn"] * 9)

    counts = sections._withdrawn_counts("2026-11-15", rosters_dir=tmp_path)

    assert counts == {"001": 2, "024": 0}


def test_withdrawn_counts_falls_back_to_newest_and_handles_missing_dir(tmp_path: Path) -> None:
    _write_roster(tmp_path, "2026-12-01", "MATH-UA_122_005_1268", ["Withdrawn"])
    assert sections._withdrawn_counts("2026-11-01", rosters_dir=tmp_path) == {"005": 1}
    assert sections._withdrawn_counts("2026-11-01", rosters_dir=tmp_path / "missing") == {}


def test_dashboard_html_has_withdrawn_column() -> None:
    df = pd.DataFrame([{"section": "001", "enrolled": 120, "withdrawn": 5}])
    html = sections._render_dashboard_html(df, title="T")
    assert "<th>Enrolled</th><th>Withdrawn</th>" in html
    assert "r.withdrawn" in html
