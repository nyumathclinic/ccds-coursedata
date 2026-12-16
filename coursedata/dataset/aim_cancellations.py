"""``dataset get aim --cancellations``: Moses Center sessions for students no longer in the course.

Reads AIM's Testing > Upcoming Exams (read-only) and the newest enrollment snapshot in
``PROCESSED_DATA_DIR/enrollment/<date>/``. A future session is listed when its student has
dropped or withdrawn from every section, or is on no roster. Only sessions for this course
(the subject and number in the roster file names, e.g. ``MATH-UA_122_016_1268``) are considered.

The list goes to ``PROCESSED_DATA_DIR/aim/moses_cancellations_<date>.xlsx``, ready to send to
the Moses Center. Sessions already reported are kept in ``INTERIM_DATA_DIR/aim-cancellations.json``;
a macOS notification goes out only when there are new ones. Nothing about a student is logged,
only counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re

from loguru import logger

from coursedata.enrollment import ENROLLED, StudentStatus, latest_roster_dir, student_statuses

LEDGER_NAME = "aim-cancellations.json"
NOT_ON_ROSTER = "Not on roster"
# Statuses meaning AIM itself no longer expects the student; everything else is still booked.
CLOSED_STATUS = re.compile(r"cancel|denied|declin|reject|withdrawn|no.?show", re.IGNORECASE)
COLUMNS = [
    "Student Name",
    "NetID",
    "Email",
    "Course",
    "Section",
    "CRN",
    "Exam Type",
    "Exam Date",
    "Time",
    "AIM Status",
    "Reason",
    "Since",
]
ROSTER_STEM = re.compile(r"^(?P<subject>[A-Z]+-[A-Z]+)_(?P<course>[^_]+)_")


@dataclass
class Cancellation:
    row: object  # edubag.aim.portal.UpcomingRow
    reason: str
    since: str = ""

    def values(self) -> list:
        r = self.row
        return [
            r.name,
            r.netid,
            r.email,
            f"{r.subject} {r.course}",
            r.section,
            r.crn,
            r.type,
            r.exam_date,
            r.time_range,
            r.status,
            self.reason,
            self.since,
        ]


def course_ids(roster_csvs: list[Path]) -> set[tuple[str, str]]:
    """(subject, course number) pairs from roster file names."""
    out = set()
    for p in roster_csvs:
        m = ROSTER_STEM.match(p.stem)
        if m:
            out.add((m["subject"], m["course"]))
    return out


def find_cancellations(
    rows: list, statuses: dict[str, StudentStatus], courses: set[tuple[str, str]], today: date
) -> list[Cancellation]:
    """Future, still-booked sessions in ``courses`` whose student is not enrolled."""
    out = []
    for r in rows:
        if (r.subject, r.course) not in courses:
            continue
        if r.exam_date is not None and r.exam_date < today:
            continue
        if CLOSED_STATUS.search(r.status or ""):
            continue
        st = statuses.get(r.netid) if r.netid else None
        if st is not None and st.status == ENROLLED:
            continue
        out.append(Cancellation(r, st.status if st else NOT_ON_ROSTER, st.since if st else ""))
    out.sort(key=lambda c: (c.row.exam_date or date.max, c.row.name.casefold(), c.row.time_range))
    return out


def write_xlsx(cancellations: list[Cancellation], path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Cancel these sessions"
    ws.append(COLUMNS)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for c in cancellations:
        ws.append(c.values())
    date_col = COLUMNS.index("Exam Date") + 1
    for (cell,) in ws.iter_rows(min_row=2, min_col=date_col, max_col=date_col):
        cell.number_format = "yyyy-mm-dd"
    ws.freeze_panes = "A2"
    for i, name in enumerate(COLUMNS, start=1):
        width = max([len(name)] + [len(str(c.values()[i - 1] or "")) for c in cancellations])
        ws.column_dimensions[get_column_letter(i)].width = min(width + 2, 50)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def load_reported(ledger: Path) -> dict[str, str]:
    if not ledger.exists():
        return {}
    return dict(json.loads(ledger.read_text()).get("reported", {}))


def save_reported(ledger: Path, reported: dict[str, str]) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"version": 1, "reported": reported}, indent=2, sort_keys=True) + "\n"
    )
    tmp.replace(ledger)


def run(
    rows: list,
    enrollment_dir: Path,
    output_dir: Path,
    ledger: Path,
    today: date,
    notify=None,
) -> tuple[list[Cancellation], list[Cancellation], Path | None]:
    """Build the list, write the xlsx (when non-empty), and notify about new sessions.

    Returns (all cancellations, new ones, xlsx path or None).
    """
    snapshot = latest_roster_dir(enrollment_dir) if enrollment_dir.exists() else None
    if snapshot is None:
        raise FileNotFoundError(f"No dated enrollment snapshot under {enrollment_dir}")
    csvs = sorted(snapshot.glob("*.csv"))
    courses = course_ids(csvs)
    if not courses:
        raise FileNotFoundError(
            f"No roster CSVs named like SUBJECT_COURSE_SECTION_TERM in {snapshot}"
        )
    found = find_cancellations(rows, student_statuses(csvs), courses, today)
    reported = load_reported(ledger)
    new = [c for c in found if c.row.key not in reported]
    path = (
        write_xlsx(found, output_dir / f"moses_cancellations_{today.isoformat()}.xlsx")
        if found
        else None
    )
    logger.info(
        f"Rosters {snapshot.name}: {len(found)} AIM session(s) to cancel ({len(new)} new) "
        f"of {sum((r.subject, r.course) in courses for r in rows)} upcoming for this course"
    )
    if new:
        if notify is not None:
            notify(f"{len(new)} new AIM session(s) to cancel: {path}")
        for c in new:
            reported[c.row.key] = today.isoformat()
        save_reported(ledger, reported)
    return found, new, path
