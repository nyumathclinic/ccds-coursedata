"""Rubric spot checks, on synthetic evaluations only (fake graders, fake submission IDs)."""

from datetime import UTC, datetime, timedelta
import json
import zipfile

import pandas as pd
import pytest

from coursedata.dataset.gradescope import spotcheck
from coursedata.dataset.gradescope.spotcheck import (
    SpotCheckConfig,
    build_flags,
    draw_samples,
    grader_summary,
    merge_verdicts,
    peer_outliers,
    read_verdicts,
    render_checklist,
    shared_problems,
    update_seen,
)

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
CFG = SpotCheckConfig(
    seed="t",
    early_n=3,
    rate=0.05,
    single_rate=0.10,
    min_per_grader=2,
    max_flagged=2,
    min_n=10,
    z=2.5,
)


def _data():
    """FR.1 is shared by Ann, Bo and Cy; Cy rarely applies "Correct", so scores lower than peers.
    FR.2 is graded by Di alone, who sometimes adjusts with no comment and no rubric item."""
    ev, applied = [], []
    rubric = pd.DataFrame(
        [
            {"assignment_id": "201", "number": "1", "rubric_number": "1.1", "description": "Correct", "points": 4.0,
             "position": 1, "scoring": "positive", "problem": "FR.1"},
            {"assignment_id": "201", "number": "1", "rubric_number": "1.2", "description": "One slip", "points": 2.0,
             "position": 2, "scoring": "positive", "problem": "FR.1"},
            {"assignment_id": "201", "number": "2", "rubric_number": "2.1", "description": "Correct", "points": 5.0,
             "position": 1, "scoring": "positive", "problem": "FR.2"},
        ]
    )  # fmt: skip
    q = 1000

    def add(problem, number, grader, item, score, max_points, adjustment=None, comment=False):
        nonlocal q
        q += 1
        qsid = str(q)
        ev.append(
            {"assignment_id": "201", "number": number, "submission_id": str(q + 50000), "question_submission_id": qsid,
             "graded": grader is not None, "grader": grader, "score": score, "max_points": max_points,
             "adjustment": adjustment, "has_comment": comment, "comment_length": 5 if comment else 0,
             "items_applied": int(item is not None), "part": "FR", "version": "A", "course": "1",
             "problem": problem, "question_id": "77" + number}
        )  # fmt: skip
        if item is not None:
            applied.append({"assignment_id": "201", "number": number, "question_submission_id": qsid,
                            "rubric_number": item, "problem": problem})  # fmt: skip

    for grader, correct in (("Ann", 24), ("Bo", 24), ("Cy", 6)):
        for i in range(30):
            ok = i < correct
            add("FR.1", "1", grader, "1.1" if ok else "1.2", 4.0 if ok else 2.0, 4.0)
    for i in range(20):
        if i % 4 == 0:
            add(
                "FR.2", "2", "Di", None, 3.0, 5.0, adjustment=3.0
            )  # adjustment, no comment, no rubric item
        else:
            add("FR.2", "2", "Di", "2.1", 5.0, 5.0)
    add("FR.2", "2", None, None, None, 5.0)  # ungraded
    add("FR.1", "1", "Gradescope AI", "1.1", 4.0, 4.0)  # ignored grader
    return pd.DataFrame(ev), pd.DataFrame(applied), rubric


def _samples(prior=None, seen=None):
    evals, applied, rubric = _data()
    flags = build_flags(evals, CFG)
    seen = update_seen(flags, pd.DataFrame() if seen is None else seen, NOW)
    outliers = peer_outliers(flags, applied, rubric, CFG)
    return flags, outliers, draw_samples(flags, outliers, applied, rubric, seen, CFG, prior, NOW)


def test_build_flags():
    evals, _, _ = _data()
    flags = build_flags(evals, CFG)
    assert flags["graded"].all() and "Gradescope AI" not in set(flags["grader"])
    di = flags[flags["grader"] == "Di"]
    assert di["unexplained_adjustment"].sum() == 5
    assert di["no_rubric"].sum() == 5
    assert flags[flags["grader"] != "Di"]["adjusted"].sum() == 0


def test_shared_problems_and_peer_outliers():
    evals, applied, rubric = _data()
    flags = build_flags(evals, CFG)
    assert shared_problems(flags, CFG) == {"FR.1"}
    out = peer_outliers(flags, applied, rubric, CFG)
    assert set(out["grader"]) == {"Cy"}  # Ann and Bo agree; Di is alone on FR.2
    kinds = set(zip(out["kind"], out["item"]))
    assert (
        ("item", "Correct") in kinds
        and ("item", "One slip") in kinds
        and ("score", "mean percent") in kinds
    )
    score = out[out["kind"] == "score"].iloc[0]
    assert score["z"] < 0 and score["grader_rate"] < score["overall"]


def test_draw_samples_reasons_and_coverage():
    _, _, samples = _samples()
    by = samples.set_index("question_submission_id")
    # Every grader and problem is sampled, early ones included.
    assert set(zip(samples["grader"], samples["problem"])) == {
        ("Ann", "FR.1"),
        ("Bo", "FR.1"),
        ("Cy", "FR.1"),
        ("Di", "FR.2"),
    }
    for (grader, problem), g in samples.groupby(["grader", "problem"]):
        assert g["reasons"].str.contains("among first 3").sum() == 3
    # Di's unexplained adjustments are sampled (up to max_flagged).
    di = samples[samples["grader"] == "Di"]
    assert di["reasons"].str.contains("adjustment without comment").sum() == CFG.max_flagged
    # Cy's outliers bring in evaluations behind them.
    cy = samples[samples["grader"] == "Cy"]
    assert cy["reasons"].str.contains("than peers").any()
    assert json.loads(by.iloc[0]["items"])  # rubric items are listed for the checker
    # No student identifiers in the samples.
    assert not {"First Name", "Last Name", "Email", "SID"} & set(samples.columns)


def test_samples_are_stable_and_never_dropped():
    _, _, first = _samples()
    _, _, again = _samples()
    assert first["question_submission_id"].tolist() == again["question_submission_id"].tolist()
    # A sample from an earlier run that would not be drawn now is kept, with its original time.
    extra = first.iloc[[0]].copy()
    extra["question_submission_id"] = "999999"
    extra["sampled_at"] = (NOW - timedelta(days=1)).isoformat()
    prior = pd.concat([first, extra], ignore_index=True)
    _, _, merged = _samples(prior=prior)
    assert "999999" in set(merged["question_submission_id"])
    assert len(merged) == len(first) + 1


def test_early_samples_follow_first_seen():
    evals, _, _ = _data()
    flags = build_flags(evals, CFG)
    ann = flags[flags["grader"] == "Ann"]["question_submission_id"].tolist()
    early = pd.DataFrame(
        {
            "question_submission_id": ann[-3:],
            "first_seen": [(NOW - timedelta(hours=2)).isoformat()] * 3,
        }
    )
    _, _, samples = _samples(seen=early)
    picked = samples[samples["reasons"].str.contains("among first") & (samples["grader"] == "Ann")]
    assert set(picked["question_submission_id"]) == set(ann[-3:])


def test_verdicts_latest_wins_and_regrade_reopens(tmp_path):
    _, _, samples = _samples()
    a, b = samples.iloc[0], samples.iloc[1]
    old = pd.DataFrame(
        [
            {"assignment_id": a["assignment_id"], "question_submission_id": a["question_submission_id"],
             "verdict": "issue", "note": "x", "reviewed_at": "2026-12-10T10:00:00Z", "score_seen": str(a["score"])},
        ]
    )  # fmt: skip
    new = pd.DataFrame(
        [
            {"assignment_id": a["assignment_id"], "question_submission_id": a["question_submission_id"],
             "verdict": "ok", "note": "fixed", "reviewed_at": "2026-12-10T11:00:00Z", "score_seen": str(a["score"])},
            {"assignment_id": b["assignment_id"], "question_submission_id": b["question_submission_id"],
             "verdict": "ok", "note": "", "reviewed_at": "2026-12-10T11:00:00Z", "score_seen": "-1"},
        ]
    )  # fmt: skip
    old.to_csv(tmp_path / "t-spot-check-verdicts.csv", index=False)
    new.to_csv(tmp_path / "t-spot-check-verdicts (1).csv", index=False)
    files = spotcheck.verdict_files("t", tmp_path, downloads=tmp_path / "none")
    verdicts = read_verdicts(files)
    assert len(verdicts) == 2
    merged = merge_verdicts(samples, verdicts).set_index("question_submission_id")
    assert merged.loc[a["question_submission_id"], "verdict"] == "ok"
    assert not merged.loc[a["question_submission_id"], "changed"]
    assert merged.loc[
        b["question_submission_id"], "changed"
    ]  # score differs from the one reviewed


def test_grader_summary_status():
    evals, applied, rubric = _data()
    flags = build_flags(evals, CFG)
    outliers = peer_outliers(flags, applied, rubric, CFG)
    _, _, samples = _samples()
    samples = merge_verdicts(samples, pd.DataFrame(columns=spotcheck.VERDICT_COLUMNS))
    di = samples["grader"] == "Di"
    samples.loc[di, "verdict"] = "ok"
    samples.loc[samples.index[di][0], "verdict"] = "issue"
    summary = grader_summary(flags, outliers, samples, CFG).set_index(["grader", "problem"])
    assert summary.loc[("Di", "FR.2"), "status"] == "issues"
    assert not summary.loc[("Di", "FR.2"), "shared"]
    assert summary.loc[("Ann", "FR.1"), "status"] == "to review"
    assert summary.loc[("Cy", "FR.1"), "outliers"]
    assert summary.loc[("Di", "FR.2"), "unexplained_adjustment"] == 5


def test_checklist_page_is_self_contained():
    _, _, samples = _samples()
    samples = merge_verdicts(samples, pd.DataFrame(columns=spotcheck.VERDICT_COLUMNS)).astype(str)
    page = render_checklist("t", "Test <1>", samples, NOW)
    assert "Test &lt;1&gt;" in page
    assert "<script src" not in page and "<link" not in page  # no external requests
    payload = page.split('id="samples">', 1)[1].split("</script>", 1)[0]
    assert len(json.loads(payload)) == len(samples)


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        SpotCheckConfig.from_config({"rate": 0.1, "bogus": 1}, "final")
    cfg = SpotCheckConfig.from_config({"parts": ["FR"]}, "final")
    assert cfg.seed == "final" and cfg.checks_part("FR") and not cfg.checks_part("MC")


EVAL_CSV = "\n".join(  # noqa: FLY002
    [
        (
            "Assignment Submission ID,Question Submission ID,First Name,Last Name,SID,Email,Sections,Score,"
            "Submission Time,Correct,No work,Adjustment,Comments,Grader,Tags"
        ),
        "1,11,F,L,N0,e@x.edu,16,4.0,t,true,false,,,Ann,",
        "2,12,F,L,N0,f@x.edu,16,0.0,t,false,true,,,Bo,",
        "",
        "Point Values,,,,,4.0,4.0,0.0",
        "Rubric Numbers,,,,,,1.1,1.2",
        "Scoring Method,positive",
    ]
)


def test_load_evaluations_before_any_grading(tmp_path):
    """No rubric item applied anywhere yet (grading just started): tables keep part/version/course."""
    from coursedata.dataset.gradescope.grading import Exam, Part, Snapshot

    ungraded = EVAL_CSV.replace(",true,false,,,Ann,", ",false,false,,,,").replace(
        ",false,true,,,Bo,", ",false,false,,,,"
    )
    snap_dir = tmp_path / "snap"
    (snap_dir / "1").mkdir(parents=True)
    with zipfile.ZipFile(snap_dir / "1" / "201_evaluations.zip", "w") as zf:
        zf.writestr("Exam_A/", "")
        zf.writestr("Exam_A/1_Question_1.csv", ungraded)
    exam = Exam(
        key="t", title="T", roster="*.csv", parts=[Part("FR", "1", ["20"])], graders={},
        spotcheck=SpotCheckConfig(seed="t"),
    )  # fmt: skip
    snap = Snapshot(
        fetched_at=NOW,
        versions=pd.DataFrame(
            {
                "part": ["FR"],
                "course": ["1"],
                "container": ["20"],
                "assignment_id": ["201"],
                "label": ["A"],
                "evaluations_zip": ["201_evaluations.zip"],
                "version": ["A"],
            }
        ),
        progress=pd.DataFrame(
            {
                "assignment_id": ["201"],
                "question_id": ["771"],
                "number": ["1"],
                "gs_number": ["1"],
                "part": ["FR"],
            }
        ),
        scores=pd.DataFrame(),
    )
    loaded = spotcheck.load_evaluations(exam, snap, snap_dir)
    assert loaded.applied.empty
    for df in (loaded.evaluations, loaded.rubric, loaded.applied):
        assert {"part", "version", "course", "problem"} <= set(df.columns)


def test_end_to_end_process_and_report(tmp_path, monkeypatch):
    """Snapshot with an evaluations zip -> process -> local dashboard + checklist; public page has neither."""
    from coursedata.dataset.gradescope import grading
    from coursedata.dataset.gradescope.grading import Exam, Part, Snapshot

    snap_dir = tmp_path / "snap"
    (snap_dir / "1").mkdir(parents=True)
    with zipfile.ZipFile(snap_dir / "1" / "201_evaluations.zip", "w") as zf:
        zf.writestr("Exam_A/", "")
        zf.writestr("Exam_A/1_Question_1.csv", EVAL_CSV)
    exam = Exam(
        key="t", title="T", roster="*.csv", parts=[Part("FR", "1", ["20"])], graders={},
        spotcheck=SpotCheckConfig(seed="t"),
    )  # fmt: skip
    snap = Snapshot(
        fetched_at=NOW,
        versions=pd.DataFrame(
            {
                "part": ["FR"],
                "course": ["1"],
                "container": ["20"],
                "assignment_id": ["201"],
                "label": ["A"],
                "evaluations_zip": ["201_evaluations.zip"],
                "version": ["A"],
            }
        ),
        progress=pd.DataFrame(
            {
                "assignment_id": ["201"],
                "question_id": ["771"],
                "number": ["1"],
                "gs_number": ["1"],
                "part": ["FR"],
            }
        ),
        scores=pd.DataFrame(),
    )
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(spotcheck, "DOWNLOADS_DIR", tmp_path / "downloads")
    summary = spotcheck.process(exam, snap, snap_dir, out)
    assert set(summary["grader"]) == {"Ann", "Bo"}
    samples = spotcheck.read_samples(out)
    assert set(samples["question_id"]) == {"771"}
    for f in ("evaluations.csv", "spot_checks.csv", "grader_summary.csv", "evaluations_seen.csv"):
        text = (out / f).read_text()
        assert "e@x.edu" not in text and "N0" not in text

    section = spotcheck.adherence_section(spotcheck.read_summary(out))
    assert "Rubric adherence" in section and "Ann" in section

    # render_dashboard: section only on the local page.
    from tests.test_gradescope_grading import ROSTER, _exam, _snapshot

    e, s = _exam(), _snapshot()
    students = grading.build_students(e, s, ROSTER)
    progress = grading.build_progress(e, s).assign(rate_per_hour=None, finish=None, status=None)
    stats = grading.build_stats(e, s, students)
    unmatched = grading.build_unmatched(s)
    args = (e, students, progress, stats, unmatched, NOW)
    local = grading.render_dashboard(*args, now=NOW, adherence=summary)
    public = grading.render_dashboard(*args, now=NOW, public=True, adherence=summary)
    assert "Rubric adherence" in local and "spot_checks.html" in local
    assert (
        "Rubric adherence" not in public
        and "spot_checks" not in public
        and "Ann</b>" not in public
    )
