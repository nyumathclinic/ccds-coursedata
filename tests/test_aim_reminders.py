"""``get aim --reminders``: synthetic AIM rows and rosters only."""

from datetime import date
from email import message_from_bytes

from edubag.aim.client import AimSnapshot
from edubag.aim.portal import AccommodationRow, ExamDateRow, UpcomingRow
import pytest

from coursedata.dataset import aim_reminders as ar
from coursedata.gmail_drafts import GmailDrafter, build_message

EXAM_DAY = date(2027, 2, 24)
HEADER = "Campus ID,Last Name,First Name,Email Address,Status,Status Notes,Dropped Date"


def _exam(type_="Exam", day=EXAM_DAY, crn="20001", course="122"):
    return ExamDateRow(crn, "MATH-UA", course, "001", type_, day, "75", 0)


def _req(netid, crn="20001", status="Emailed", alt=True, course="122"):
    return AccommodationRow(
        crn,
        "MATH-UA",
        course,
        "001",
        f"Pat {netid.upper()}",
        f"{netid}@nyu.edu",
        status,
        "1.50",
        alt,
    )


def _session(netid, type_="Exam", day=EXAM_DAY, status="Approved", course="122"):
    return UpcomingRow(
        "20001",
        "MATH-UA",
        course,
        "001",
        "x",
        f"{netid}@nyu.edu",
        type_,
        day,
        "9-11",
        status,
        "",
        [],
    )


@pytest.fixture
def rosters(tmp_path):
    d = tmp_path / "enrollment" / "2027-02-01"
    d.mkdir(parents=True)
    lines = [HEADER] + [
        f"N{i},L,F,{n}@nyu.edu,Enrolled,,"
        for i, n in enumerate(["aa1", "bb2", "cc3", "dd4", "ff6", "gg7", "hh9", "ii0", "jj1"])
    ]
    lines += ["N9,L,F,ee5@nyu.edu,Dropped,,2027-01-30", "N8,L,F,ww8@nyu.edu,Enrolled,Withdrawn,"]
    (d / "MATH-UA_122_001_1274_enrollment.csv").write_text("\n".join(lines) + "\n")
    return tmp_path / "enrollment"


@pytest.fixture
def cfg():
    return ar.ReminderConfig(
        types=ar.DEFAULT_TYPES,
        lead_days=[14, 7],
        match_before=2,
        match_after=7,
        template=ar.DEFAULT_TEMPLATE,
    )


def _snapshot():
    return AimSnapshot(
        exam_dates=[
            _exam(),
            _exam("Quiz"),  # never reminded
            _exam("Final", date(2027, 5, 12)),  # too far away
            _exam(course="120", crn="30001"),  # another course
        ],
        accommodations=[
            _req("aa1"),  # needs a reminder
            _req("bb2"),  # booked on the day
            _req("cc3"),  # booked on an approved alternate date (2 days later)
            _req("hh9"),  # make-up 6 days after the exam
            _req("ii0"),  # booked 3 days before: outside the window
            _req("jj1"),  # booked 8 days after: outside the window
            _req("dd4", status="Cancelled"),
            _req("ee5"),  # dropped
            _req("ww8"),  # withdrawn
            _req("ff6", alt=False),  # no alternative testing
            _req("gg7"),  # booked, but that session was cancelled
            _req("aa1", crn="30001", course="120"),  # other course
        ],
        upcoming=[
            _session("bb2"),
            _session("cc3", day=date(2027, 2, 26)),
            _session("hh9", day=date(2027, 3, 2)),
            _session("ii0", day=date(2027, 2, 21)),
            _session("jj1", day=date(2027, 3, 4)),
            _session("gg7", status="Cancelled"),
            _session("aa1", type_="Quiz"),  # a quiz booking is not an exam booking
        ],
    )


class FakeDrafter:
    def __init__(self, fail_after=None):
        self.messages, self.fail_after = [], fail_after

    def create(self, msg):
        if self.fail_after is not None and len(self.messages) >= self.fail_after:
            raise RuntimeError("Gmail down")
        self.messages.append(msg)
        return f"d{len(self.messages)}"


def _run(rosters, tmp_path, cfg, today, drafter, notes=None):
    return ar.run(
        _snapshot(),
        rosters,
        tmp_path / "aim",
        tmp_path / "interim" / ar.LEDGER_NAME,
        today,
        cfg,
        drafter=drafter,
        notify=(notes.append if notes is not None else None),
    )


def test_who_needs_a_reminder(rosters, tmp_path, cfg):
    d = FakeDrafter()
    notes = []
    due, path = _run(rosters, tmp_path, cfg, date(2027, 2, 10), d, notes)  # 14 days out
    assert [(r.student.netid, r.threshold) for r in due] == [
        ("aa1", 14),
        ("gg7", 14),
        ("ii0", 14),
        ("jj1", 14),
    ]
    assert [m["To"] for m in d.messages] == [
        "aa1@nyu.edu",
        "gg7@nyu.edu",
        "ii0@nyu.edu",
        "jj1@nyu.edu",
    ]
    assert notes == ["4 AIM booking reminder draft(s) in Gmail"]
    assert path.name == "aim_reminders_2027-02-10.xlsx"
    from openpyxl import load_workbook

    ws = load_workbook(path).active
    assert [c.value for c in ws[1]] == ar.COLUMNS and ws.max_row == 5


def test_thresholds_and_ledger(rosters, tmp_path, cfg):
    d = FakeDrafter()
    assert len(_run(rosters, tmp_path, cfg, date(2027, 2, 9), d)[0]) == 0  # 15 days: not yet
    assert len(_run(rosters, tmp_path, cfg, date(2027, 2, 10), d)[0]) == 4  # 14-day
    assert len(_run(rosters, tmp_path, cfg, date(2027, 2, 12), d)[0]) == 0  # already drafted at 14
    due, _ = _run(rosters, tmp_path, cfg, date(2027, 2, 17), d)  # 7-day
    assert {r.threshold for r in due} == {7} and len(due) == 4
    assert len(_run(rosters, tmp_path, cfg, date(2027, 2, 20), d)[0]) == 0
    assert len(_run(rosters, tmp_path, cfg, date(2027, 2, 25), d)[0]) == 0  # exam is past
    assert len(d.messages) == 8


def test_missed_threshold_drafts_once(rosters, tmp_path, cfg):
    d = FakeDrafter()
    due, _ = _run(rosters, tmp_path, cfg, date(2027, 2, 20), d)  # first run, 4 days out
    assert {r.threshold for r in due} == {7} and len(d.messages) == 4
    assert _run(rosters, tmp_path, cfg, date(2027, 2, 21), d)[0] == []


def test_dry_run_drafts_and_records_nothing(rosters, tmp_path, cfg):
    due, path = _run(rosters, tmp_path, cfg, date(2027, 2, 10), None)
    assert len(due) == 4 and path.name.endswith("_dry-run.xlsx")
    assert not (tmp_path / "interim" / ar.LEDGER_NAME).exists()


def test_partial_failure_records_what_was_drafted(rosters, tmp_path, cfg):
    with pytest.raises(RuntimeError):
        _run(rosters, tmp_path, cfg, date(2027, 2, 10), FakeDrafter(fail_after=1))
    d = FakeDrafter()
    due, _ = _run(rosters, tmp_path, cfg, date(2027, 2, 10), d)
    assert [r.student.netid for r in due] == ["gg7", "ii0", "jj1"]


def test_render_default_template(rosters, tmp_path, cfg):
    d = FakeDrafter()
    _run(rosters, tmp_path, cfg, date(2027, 2, 23), d)  # tomorrow
    msg = d.messages[0]
    assert (
        msg["Subject"]
        == "Reminder: schedule your testing center appointment for the MATH-UA 122 Exam (Wed Feb 24)"
    )
    body = msg.get_content()
    assert body.startswith("Hi Pat,") and "Wednesday, February 24, which is tomorrow" in body


def test_template_from_file_and_errors(tmp_path):
    (tmp_path / "t.txt").write_text(
        "Subject: {exam_type} on {exam_date:%m/%d}\n\nHi {first_name}, {when}.\n"
    )
    cfg = ar.ReminderConfig.from_config(
        {"template": "t.txt", "lead_days": [7, 21], "cc": "ta@nyu.edu"}, tmp_path
    )
    assert cfg.lead_days == [21, 7] and cfg.cc == "ta@nyu.edu"
    r = ar.Reminder(_exam(), _req("aa1"), 9, 21)
    assert ar.render(cfg.template, r) == ("Exam on 02/24", "Hi Pat, in 9 days.\n")
    with pytest.raises(ValueError):
        ar.render("Hello\n", r)
    with pytest.raises(ValueError):
        ar.ReminderConfig.from_config({"lead_days": []}, tmp_path)


def test_gmail_draft_request():
    calls = {}

    class Svc:
        def users(self):
            return self

        def drafts(self):
            return self

        def create(self, userId, body):
            calls["userId"], calls["body"] = userId, body
            return self

        def execute(self):
            return {"id": "r123"}

    import base64

    msg = build_message("aa1@nyu.edu", "Subj", "Body\n", cc="ta@nyu.edu")
    assert GmailDrafter(service=Svc()).create(msg) == "r123"
    assert calls["userId"] == "me"
    sent = message_from_bytes(base64.urlsafe_b64decode(calls["body"]["message"]["raw"]))
    assert (sent["To"], sent["Cc"], sent["Subject"]) == ("aa1@nyu.edu", "ta@nyu.edu", "Subj")
