"""Brightspace grade-import CSVs of a Gradescope exam's scores, one per Brightspace site.

Configured per exam, next to its grading dashboard::

    [tool.coursedata.gradescope.grading.final.brightspace]
    items = { MC = "Final Exam MC", FR = "Final Exam FR", Total = "Final Exam Total" }

    [tool.coursedata.gradescope.grading.final.brightspace.sites]   # Brightspace site -> lecture sections
    "611380" = ["001"]
    "611376" = ["006", "011"]

``python -m coursedata.dataset process gradescope-brightspace final`` takes a fresh grading snapshot
(``--no-fetch``: the newest one) and writes, for each site,
``PROCESSED_DATA_DIR/gradescope/grading/<exam>/brightspace/<snapshot>/<site>_<sections>_<exam>.csv``
with columns ``Username`` and ``<item> Points Grade`` for each part and the total, in the form
Brightspace's Grades → Import expects. A part's cell is blank until that part is graded, and the
total is blank until every part is, so a re-run later fills in more. Students are placed by the
exam roster's ``Section``; one whose section belongs to no site is left out, with a warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger
import pandas as pd

from . import grading

POINTS_GRADE = " Points Grade"
TOTAL = "Total"


@dataclass
class ExportConfig:
    items: dict[str, str]  # part name (or "Total") -> Brightspace grade item name
    sites: dict[str, list[str]]  # Brightspace course ID -> lecture sections

    @property
    def site_of(self) -> dict[str, str]:
        return {section: site for site, sections in self.sites.items() for section in sections}


def export_config(exam: grading.Exam, cfg: dict | None = None) -> ExportConfig:
    """The exam's ``brightspace`` table.

    Raises:
        ValueError: If it is missing, names an item for a part the exam doesn't have, lacks an
            item for a part, lists no sites, or lists a section under two sites.
    """
    where = f"[tool.coursedata.gradescope.grading.{exam.key}.brightspace]"
    if cfg is None:
        cfg = (grading.GRADING_CONFIG.get(exam.key) or {}).get("brightspace")
    if not cfg:
        raise ValueError(f"No {where} table in pyproject.toml")
    items = {str(k): str(v) for k, v in (cfg.get("items") or {}).items()}
    names = [p.name for p in exam.parts]
    unknown = set(items) - set(names) - {TOTAL}
    if unknown:
        raise ValueError(f"{where} items names parts the exam doesn't have: {sorted(unknown)} (parts: {names})")
    missing = [n for n in [*names, TOTAL] if n not in items]
    if missing:
        raise ValueError(f"{where} items has no Brightspace item for: {missing}")
    sites = {str(site): [str(s) for s in sections] for site, sections in (cfg.get("sites") or {}).items()}
    if not sites:
        raise ValueError(f"{where}.sites lists no Brightspace sites")
    seen: dict[str, str] = {}
    for site, sections in sites.items():
        for section in sections:
            if section in seen:
                raise ValueError(f"{where}.sites lists section {section} under both {seen[section]} and {site}")
            seen[section] = site
    return ExportConfig(items=items, sites=sites)


def _site(section, site_of: dict[str, str]) -> str | None:
    """The site of a student's section; a Gradescope "Sections" value may list several."""
    if pd.isna(section):
        return None
    for s in str(section).split(","):
        if s.strip() in site_of:
            return site_of[s.strip()]
    return None


def build_site_frames(
    exam: grading.Exam, students: pd.DataFrame, cfg: ExportConfig
) -> tuple[dict[str, pd.DataFrame], int]:
    """One import frame per site (every configured site, even if empty), and how many students
    belong to no site."""
    df = students.copy()
    df["site"] = df["Section"].map(lambda s: _site(s, cfg.site_of))
    unplaced = int(df["site"].isna().sum())
    out = pd.DataFrame({"Username": df["Email"].str.strip().str.lower().str.partition("@")[0]})
    for part in exam.parts:
        p = part.name
        graded = df[f"{p} Status"] == "Graded"
        out[cfg.items[p] + POINTS_GRADE] = pd.to_numeric(df[f"{p} Score"], errors="coerce").where(graded).round(2)
    out[cfg.items[TOTAL] + POINTS_GRADE] = pd.to_numeric(df["Total Score"], errors="coerce").round(2)
    out["site"] = df["site"]
    out = out[out["Username"].fillna("").astype(bool) & out["site"].notna()]
    frames = {
        site: out[out["site"] == site].drop(columns="site").sort_values("Username").reset_index(drop=True)
        for site in cfg.sites
    }
    return frames, unplaced


def write_import_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write ``frame`` in Brightspace's import format (``#`` line markers, End-of-Line Indicator)."""
    from edubag.brightspace.gradebook import Gradebook

    gb = Gradebook()
    gb.grades = frame.copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    gb.to_csv(path)
    return path


def run(exam_key: str | None = None, fetch: bool = True) -> Path:
    """Write the exam's import CSVs from a fresh (or, with ``fetch=False``, the newest) snapshot."""
    exam = grading.load_exam(exam_key)
    cfg = export_config(exam)
    if fetch:
        snapshot_dir = grading._get_impl(exam.key, homework=False)
    else:
        found = grading.snapshots(exam)
        if not found:
            raise FileNotFoundError(f"No grading snapshots in {exam.raw_dir}; run without --no-fetch")
        snapshot_dir = found[-1]
    snap = grading.load_snapshot(exam, snapshot_dir)
    students = grading.build_students(exam, snap, grading.load_roster(exam))
    frames, unplaced = build_site_frames(exam, students, cfg)

    out_dir = exam.processed_dir / "brightspace" / snapshot_dir.name
    for site, frame in frames.items():
        path = write_import_csv(frame, out_dir / f"{site}_{'-'.join(cfg.sites[site])}_{exam.key}.csv")
        filled = {p.name: int(frame[cfg.items[p.name] + POINTS_GRADE].notna().sum()) for p in exam.parts}
        total = int(frame[cfg.items[TOTAL] + POINTS_GRADE].notna().sum())
        parts = ", ".join(f"{n} {c}" for n, c in filled.items())
        logger.info(f"{path.name}: {len(frame)} students; graded {parts}; Total {total}")

    if unplaced:
        logger.warning(f"{unplaced} student(s) are in no configured site's sections; left out of every file")
    unmatched = len(grading.build_unmatched(snap))
    if unmatched:
        logger.warning(f"{unmatched} submission(s) are not matched to a student; their scores are in no file")
    ungraded = int((snap.scores["Status"] != "Graded").sum())
    if ungraded:
        logger.warning(f"{ungraded} submission(s) are not fully graded; their cells are blank")
    logger.success(f"Wrote Brightspace import CSVs for '{exam.title}' (snapshot {snapshot_dir.name}) to {out_dir}")
    return out_dir
