"""``dataset get aim --reminders``: Gmail drafts for accommodated students who haven't booked.

For each class exam on AIM's Exam Dates page whose type is in ``types`` (default Exam, Midterm,
Final; never quizzes) and whose date is at most ``max(lead_days)`` away, this finds the students
whose accommodation request for that CRN is active (not Cancelled) and includes Alternative
Testing, who are Enrolled in the newest roster snapshot, and who have no Upcoming Exams session
of that type from ``match_before`` days before to ``match_after`` days after the exam date
(make-ups are usually after). Each one gets a personalized Gmail draft
(you review and send) once per ``lead_days`` threshold reached; a run that misses a threshold
drafts only the current one. Configure in pyproject.toml::

    [tool.coursedata.aim.reminders]
    types      = ["Exam", "Midterm", "Final"]
    lead_days  = [14, 7]
    match_before = 2
    match_after  = 7
    # template = "references/aim-reminder.txt"   # default: DEFAULT_TEMPLATE below
    # cc       = "someone@nyu.edu"

A template's first line is ``Subject: ...``; the rest is the body. Fields: {first_name},
{full_name}, {course}, {section}, {crn}, {exam_type}, {exam_date} (a date: use e.g.
{exam_date:%A, %B %-d}), {when} ("today", "tomorrow", "in 9 days"), {days_left}, {aim_url}.

What was drafted goes to ``PROCESSED_DATA_DIR/aim/aim_reminders_<date>.xlsx``, and to the ledger
``INTERIM_DATA_DIR/aim-reminders.json`` so nothing is drafted twice. ``--dry-run`` writes the
xlsx only. Only counts are logged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path

from loguru import logger

from coursedata.enrollment import ENROLLED, StudentStatus, latest_roster_dir, student_statuses

from .aim_cancellations import CLOSED_STATUS, course_ids, write_table

LEDGER_NAME = "aim-reminders.json"
DEFAULT_TYPES = ["Exam", "Midterm", "Final"]
DEFAULT_LEAD_DAYS = [14, 7]
DEFAULT_MATCH_BEFORE = 2
DEFAULT_MATCH_AFTER = 7
AIM_URL = "https://bachelor.accessiblelearning.com/NYU/"
DEFAULT_TEMPLATE = """\
Subject: Reminder: schedule your testing center appointment for the {course} {exam_type} ({exam_date:%a %b %-d})

Hi {first_name},

You have testing accommodations with the Moses Center for {course}, but AIM doesn't show an
appointment for the {exam_type} on {exam_date:%A, %B %-d}, which is {when}.

Please schedule it in AIM ({aim_url}) as soon as you can; the testing center needs advance
notice. If you have already made other arrangements, or don't plan to use your testing
accommodations for this exam, you can ignore this message.
"""
COLUMNS = [
    "Student Name",
    "NetID",
    "Email",
    "Course",
    "Section",
    "CRN",
    "Exam Type",
    "Exam Date",
    "Days Left",
    "Reminder",
    "Draft",
]


@dataclass
class ReminderConfig:
    types: list[str]
    lead_days: list[int]
    match_before: int
    match_after: int
    template: str
    cc: str | None = None

    @classmethod
    def from_config(cls, cfg: dict, root: Path) -> ReminderConfig:
        lead = sorted({int(d) for d in cfg.get("lead_days", DEFAULT_LEAD_DAYS)}, reverse=True)
        if not lead or min(lead) < 0:
            raise ValueError(
                "[tool.coursedata.aim.reminders].lead_days must be non-negative day counts"
            )
        template = DEFAULT_TEMPLATE
        if cfg.get("template"):
            path = Path(cfg["template"])
            template = (path if path.is_absolute() else root / path).read_text(encoding="utf-8")
        return cls(
            types=list(cfg.get("types", DEFAULT_TYPES)),
            lead_days=lead,
            match_before=int(cfg.get("match_before", DEFAULT_MATCH_BEFORE)),
            match_after=int(cfg.get("match_after", DEFAULT_MATCH_AFTER)),
            template=template,
            cc=cfg.get("cc"),
        )


@dataclass
class Reminder:
    exam: object  # edubag.aim.portal.ExamDateRow
    student: object  # edubag.aim.portal.AccommodationRow
    days_left: int
    threshold: int
    draft_id: str = ""

    @property
    def key(self) -> str:
        e = self.exam
        return f"{self.student.netid}|{e.crn}|{e.type}|{e.exam_date.isoformat()}"

    def fields(self) -> dict:
        e, s = self.exam, self.student
        when = {0: "today", 1: "tomorrow"}.get(self.days_left, f"in {self.days_left} days")
        return {
            "first_name": s.name.split()[0] if s.name else "",
            "full_name": s.name,
            "course": f"{e.subject} {e.course}",
            "section": e.section,
            "crn": e.crn,
            "exam_type": e.type,
            "exam_date": e.exam_date,
            "days_left": self.days_left,
            "when": when,
            "aim_url": AIM_URL,
        }

    def values(self) -> list:
        e, s = self.exam, self.student
        return [
            s.name,
            s.netid,
            s.email,
            f"{e.subject} {e.course}",
            e.section,
            e.crn,
            e.type,
            e.exam_date,
            self.days_left,
            f"{self.threshold}-day",
            self.draft_id or "",
        ]


def render(template: str, reminder: Reminder) -> tuple[str, str]:
    """(subject, body) from a template whose first line is ``Subject: ...``."""
    first, _, rest = template.partition("\n")
    if not first.lower().startswith("subject:"):
        raise ValueError("A reminder template must start with a 'Subject: ...' line")
    f = reminder.fields()
    return first.split(":", 1)[1].strip().format(**f), rest.lstrip("\n").format(**f)


def is_booked(student, exam, upcoming: list, before: int, after: int) -> bool:
    """A session of the exam's type from ``before`` days before to ``after`` days after it."""
    for u in upcoming:
        if u.netid != student.netid or (u.subject, u.course) != (exam.subject, exam.course):
            continue
        if u.type.casefold() != exam.type.casefold() or CLOSED_STATUS.search(u.status or ""):
            continue
        if u.exam_date is None or -before <= (u.exam_date - exam.exam_date).days <= after:
            return True
    return False


def due_reminders(
    snapshot,
    statuses: dict[str, StudentStatus],
    courses: set[tuple[str, str]],
    today: date,
    cfg: ReminderConfig,
    drafted: dict[str, dict[str, str]],
) -> tuple[list[Reminder], int, int]:
    """Reminders to draft now; also (exams considered, students needing a booking)."""
    types = {t.casefold() for t in cfg.types}
    horizon = max(cfg.lead_days)
    out, n_exams, n_unbooked = [], 0, 0
    for exam in snapshot.exam_dates:
        if exam.type.casefold() not in types or (exam.subject, exam.course) not in courses:
            continue
        if exam.exam_date is None:
            continue
        days_left = (exam.exam_date - today).days
        if not 0 <= days_left <= horizon:
            continue
        n_exams += 1
        threshold = min(t for t in cfg.lead_days if days_left <= t)
        for s in snapshot.accommodations:
            if s.crn != exam.crn or not s.active or not s.alternative_testing or not s.netid:
                continue
            st = statuses.get(s.netid)
            if st is None or st.status != ENROLLED:
                continue
            if is_booked(s, exam, snapshot.upcoming, cfg.match_before, cfg.match_after):
                continue
            n_unbooked += 1
            r = Reminder(exam, s, days_left, threshold)
            if str(threshold) not in drafted.get(r.key, {}):
                out.append(r)
    out.sort(key=lambda r: (r.exam.exam_date, r.exam.crn, r.student.name.casefold()))
    return out, n_exams, n_unbooked


def load_drafted(ledger: Path) -> dict[str, dict[str, str]]:
    if not ledger.exists():
        return {}
    return {k: dict(v) for k, v in json.loads(ledger.read_text()).get("drafted", {}).items()}


def save_drafted(ledger: Path, drafted: dict[str, dict[str, str]]) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "drafted": drafted}, indent=2, sort_keys=True) + "\n")
    tmp.replace(ledger)


def run(
    snapshot,
    enrollment_dir: Path,
    output_dir: Path,
    ledger: Path,
    today: date,
    cfg: ReminderConfig,
    drafter=None,
    notify=None,
) -> tuple[list[Reminder], Path | None]:
    """Find due reminders; unless ``drafter`` is None (dry run), draft each and record it.

    Returns (reminders, xlsx path or None).
    """
    from coursedata.gmail_drafts import build_message

    snap_dir = latest_roster_dir(enrollment_dir) if enrollment_dir.exists() else None
    if snap_dir is None:
        raise FileNotFoundError(f"No dated enrollment snapshot under {enrollment_dir}")
    csvs = sorted(snap_dir.glob("*.csv"))
    courses = course_ids(csvs)
    if not courses:
        raise FileNotFoundError(
            f"No roster CSVs named like SUBJECT_COURSE_SECTION_TERM in {snap_dir}"
        )
    drafted = load_drafted(ledger)
    due, n_exams, n_unbooked = due_reminders(
        snapshot, student_statuses(csvs), courses, today, cfg, drafted
    )
    for r in due:
        render(cfg.template, r)  # fail on a bad template before drafting anything

    made = 0
    if drafter is not None:
        try:
            for r in due:
                subject, body = render(cfg.template, r)
                r.draft_id = drafter.create(
                    build_message(r.student.email, subject, body, cc=cfg.cc)
                )
                drafted.setdefault(r.key, {})[str(r.threshold)] = today.isoformat()
                made += 1
        finally:
            if made:
                save_drafted(ledger, drafted)
    path = None
    if due:
        name = f"aim_reminders_{today.isoformat()}{'_dry-run' if drafter is None else ''}.xlsx"
        path = write_table(COLUMNS, [r.values() for r in due], output_dir / name, "Reminders")
    logger.info(
        f"Rosters {snap_dir.name}: {n_exams} exam(s) within {max(cfg.lead_days)} days, "
        f"{n_unbooked} accommodated student-exam(s) not booked, {len(due)} reminder(s) due, "
        f"{made} draft(s) created" + (" (dry run)" if drafter is None else "")
    )
    if made and notify is not None:
        notify(f"{made} AIM booking reminder draft(s) in Gmail")
    return due, path
