"""``get aim --cancellations``: synthetic rosters and AIM rows only."""

from datetime import date

from edubag.aim.portal import UpcomingRow
import pytest

from coursedata.dataset import aim_cancellations as ac
from coursedata.enrollment import DROPPED, ENROLLED, WITHDRAWN, student_statuses

TODAY = date(2027, 2, 10)
HEADER = "Campus ID,Last Name,First Name,Email Address,Status,Status Notes,Dropped Date"


def _roster(path, *lines):
    path.write_text("\n".join([HEADER, *lines]) + "\n")
    return path


def _row(
    netid, exam_date=date(2027, 2, 20), status="Approved", course="122", crn="20001", type_="Exam"
):
    return UpcomingRow(
        crn=crn,
        subject="MATH-UA",
        course=course,
        section="001",
        name=f"Student {netid.upper()}",
        email=f"{netid}@nyu.edu",
        type=type_,
        exam_date=exam_date,
        time_range="09:30 AM - 11:15 AM (105)",
        status=status,
        checkbox_id="",
        files=[],
    )


@pytest.fixture
def rosters(tmp_path):
    enr = tmp_path / "enrollment"
    old = enr / "2027-02-01"
    new = enr / "2027-02-09"
    old.mkdir(parents=True)
    new.mkdir()
    # The older snapshot says everyone is enrolled; only the newest counts.
    _roster(
        old / "MATH-UA_122_001_1274_enrollment.csv",
        *(f"N{i},L,F,{n}@nyu.edu,Enrolled,," for i, n in enumerate(["aa1", "bb2", "cc3", "dd4"])),
    )
    _roster(
        new / "MATH-UA_122_001_1274_enrollment.csv",
        "N0,L,F,aa1@nyu.edu,Enrolled,,",  # enrolled
        "N1,L,F,bb2@nyu.edu,Dropped,,2027-02-03",  # moved to 002 (enrolled there)
        "N2,L,F,cc3@nyu.edu,Enrolled,Withdrawn,",  # withdrew
        "N3,L,F,dd4@nyu.edu,Dropped,,2027-02-05",  # dropped
    )
    _roster(
        new / "MATH-UA_122_002_1274_enrollment.csv",
        "N1,L,F,BB2@NYU.EDU,Enrolled,Enrolled from Waitlist,",
    )
    return enr


def test_student_statuses(rosters):
    st = student_statuses(sorted((rosters / "2027-02-09").glob("*.csv")))
    assert st["aa1"].status == ENROLLED
    assert st["bb2"].status == ENROLLED  # a section switch is not leaving
    assert st["cc3"].status == WITHDRAWN
    assert (st["dd4"].status, st["dd4"].since) == (DROPPED, "2027-02-05")


def test_find_and_report(rosters, tmp_path):
    rows = [
        _row("aa1"),
        _row("bb2"),
        _row("cc3"),
        _row("dd4"),
        _row("dd4", type_="Quiz", exam_date=date(2027, 2, 12)),
        _row("ee5"),  # on no roster
        _row("cc3", exam_date=date(2027, 2, 1)),  # past
        _row("dd4", status="Cancelled"),  # AIM already cancelled it
        _row("dd4", course="120", crn="30001"),  # another course
    ]
    notes = []
    ledger = tmp_path / "interim" / ac.LEDGER_NAME
    found, new, path = ac.run(rows, rosters, tmp_path / "aim", ledger, TODAY, notify=notes.append)
    got = [(c.row.netid, c.row.type, c.reason) for c in found]
    assert got == [
        ("dd4", "Quiz", DROPPED),  # earliest exam date first
        ("cc3", "Exam", WITHDRAWN),
        ("dd4", "Exam", DROPPED),
        ("ee5", "Exam", ac.NOT_ON_ROSTER),
    ]
    assert len(new) == 4 and len(notes) == 1 and "4 new" in notes[0]
    assert path.name == "moses_cancellations_2027-02-10.xlsx"

    from openpyxl import load_workbook

    ws = load_workbook(path).active
    assert [c.value for c in ws[1]] == ac.COLUMNS
    assert ws.max_row == 5
    assert ws.cell(2, ac.COLUMNS.index("Since") + 1).value == "2027-02-05"

    # Next day: same list, nothing new, no notification; a new drop notifies about just that one.
    found2, new2, _ = ac.run(rows, rosters, tmp_path / "aim", ledger, TODAY, notify=notes.append)
    assert len(found2) == 4 and new2 == [] and len(notes) == 1
    _found3, new3, _ = ac.run(
        rows + [_row("ff6")], rosters, tmp_path / "aim", ledger, TODAY, notify=notes.append
    )
    assert [c.row.netid for c in new3] == ["ff6"] and "1 new" in notes[-1]


def test_nothing_to_cancel_writes_no_file(rosters, tmp_path):
    found, _new, path = ac.run(
        [_row("aa1")], rosters, tmp_path / "aim", tmp_path / "l.json", TODAY, notify=None
    )
    assert found == [] and path is None and not (tmp_path / "l.json").exists()


def test_missing_rosters(tmp_path):
    with pytest.raises(FileNotFoundError):
        ac.run([], tmp_path / "nope", tmp_path, tmp_path / "l.json", TODAY)
