import pandas as pd
import pytest
from test_gradescope_grading import ROSTER, _exam, _snapshot

from coursedata.dataset.gradescope import brightspace_export as bx
from coursedata.dataset.gradescope.grading import build_students

ITEMS = {"MC": "Final MC", "FR": "Final FR", "Total": "Final Total"}


def _cfg(sites=None):
    return bx.export_config(_exam(), {"items": ITEMS, "sites": sites or {"500": ["16"], "600": ["21"]}})


def _frames(sites=None):
    exam, snap = _exam(), _snapshot()
    students = build_students(exam, snap, ROSTER)
    return bx.build_site_frames(exam, students, _cfg(sites))


def test_frames_by_site_with_blank_ungraded_cells():
    frames, unplaced = _frames()
    a = frames["500"].set_index("Username")
    assert list(frames["500"].columns) == [
        "Username", "Final MC Points Grade", "Final FR Points Grade", "Final Total Points Grade"
    ]
    assert a.loc["a"].tolist() == [2.0, 17.0, 19.0]
    # b's FR is still ungraded: FR and Total blank, MC filled.
    assert a.loc["b", "Final MC Points Grade"] == 1.0
    assert a.loc["b", ["Final FR Points Grade", "Final Total Points Grade"]].isna().all()
    s21 = frames["600"].set_index("Username")
    assert sorted(s21.index) == ["c", "d"]
    assert s21.loc["c", "Final MC Points Grade"] == 0.0 and pd.isna(s21.loc["c", "Final FR Points Grade"])
    assert s21.loc["d"].isna().all()  # on the roster, nothing submitted: a row with blank cells
    # z (not on the roster) has Gradescope section "016", which no site lists.
    assert unplaced == 1


def test_several_sections_in_one_site():
    frames, unplaced = _frames({"500": ["16", "21", "016"]})
    assert sorted(frames["500"]["Username"]) == ["a", "b", "c", "d", "z"]
    assert unplaced == 0


def test_write_import_csv_has_brightspace_markers(tmp_path):
    frames, _ = _frames()
    path = bx.write_import_csv(frames["500"], tmp_path / "x" / "500.csv")
    lines = path.read_text().splitlines()
    assert lines[0] == (
        "Username,Final MC Points Grade,Final FR Points Grade,Final Total Points Grade,End-of-Line Indicator"
    )
    assert lines[1].startswith("#a,") and lines[1].endswith(",#")
    assert lines[2] == "#b,1.0,,,#"
    assert "#" not in frames["500"]["Username"].iloc[0]  # the frame itself is left unmarked


def test_config_errors():
    with pytest.raises(ValueError, match="both"):
        _cfg({"500": ["16"], "600": ["16"]})
    with pytest.raises(ValueError, match="no Brightspace item"):
        bx.export_config(_exam(), {"items": {"MC": "x", "FR": "y"}, "sites": {"500": ["16"]}})
    with pytest.raises(ValueError, match="doesn't have"):
        bx.export_config(_exam(), {"items": {**ITEMS, "XX": "z"}, "sites": {"500": ["16"]}})
    with pytest.raises(ValueError, match="no Brightspace sites"):
        bx.export_config(_exam(), {"items": ITEMS})
    with pytest.raises(ValueError, match="No"):
        bx.export_config(_exam(), {})
