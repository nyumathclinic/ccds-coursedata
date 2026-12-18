from pathlib import Path
import re

import numpy as np
import pytest

from coursedata.dataset.artifacts import (
    Exam,
    apply_file_cover,
    apply_page_serials,
    TESTING_CENTER_FILE,
    ScannedPage,
    assign_pages,
    base_version,
    code39_check_char,
    forget_batch,
    group_exams,
    unbarcoded_starts,
    hold_reason,
    infer_missing_serials,
    is_exam_serial,
    is_testing_center_form,
    mark_form_backs,
    marked_fraction,
    personalize,
    read_ledger,
    rescan_warning,
    serial_sort_key,
    serial_version,
    split_code39,
    version_label,
    write_ledger,
)


@pytest.mark.parametrize(
    "text, serial",
    [("12681049310132187", "1268104931013218"), ("1268104931013102%", "1268104931013102")],
)
def test_split_code39_valid(text, serial):
    assert split_code39(text) == (serial, True)


def test_split_code39_bad_check_char():
    assert split_code39("12681049310132188") == ("1268104931013218", False)


def test_code39_check_char():
    assert code39_check_char("1268104931013101") == "+"


def test_version_label():
    assert version_label("ch6-16A.qns") == "ch6-16A"


def test_serial_sort_key_numeric():
    assert sorted(["100", "99", "1000"], key=serial_sort_key) == ["99", "100", "1000"]


def test_infer_missing_serials_between_same_exam():
    serials = ["a", None, "a", "b"]
    covers = [True, False, False, True]
    assert infer_missing_serials(serials, covers) == ["a", "a", "a", "b"]


def test_infer_missing_serials_unread_cover_starts_next_exam():
    serials = ["a", "a", None, "b"]
    covers = [True, False, True, False]
    assert infer_missing_serials(serials, covers) == ["a", "a", "b", "b"]


def test_infer_missing_serials_last_page_before_next_cover():
    serials = ["a", "a", None, "b"]
    covers = [True, False, False, True]
    assert infer_missing_serials(serials, covers) == ["a", "a", "a", "b"]


def test_infer_missing_serials_ambiguous_stays_none():
    serials = ["a", None, "b"]
    covers = [False, False, False]
    assert infer_missing_serials(serials, covers) == ["a", None, "b"]


def _cost(true_slots: list[int | None], n_tpl: int) -> np.ndarray:
    """Cost matrix where scanned page i matches template page true_slots[i] (None: nothing)."""
    cost = np.full((len(true_slots), n_tpl), 1.0)
    for i, j in enumerate(true_slots):
        if j is not None:
            cost[i, j] = 0.1
    return cost


def test_assign_pages_restores_order():
    slots, extras = assign_pages(_cost([0, 2, 1, 3], 4), threshold=3.0)
    assert slots == [0, 2, 1, 3]
    assert extras == []


def test_assign_pages_prefers_scan_order_on_near_ties():
    # Pages 1 and 2 swapped would be cheaper by 0.04 (noise); a real misplacement costs ~1.
    cost = np.full((3, 3), 2.0)
    np.fill_diagonal(cost, 0.5)
    cost[1, 2] = cost[2, 1] = 0.48
    assert assign_pages(cost, 3.0)[0] == [0, 2, 1]
    assert assign_pages(cost, 3.0, [0, 1, 2], 0.15)[0] == [0, 1, 2]
    cost[1, 2] = cost[2, 1] = 0.0  # clearly swapped: still reordered
    assert assign_pages(cost, 3.0, [0, 1, 2], 0.15)[0] == [0, 2, 1]


def test_assign_pages_missing_page():
    slots, extras = assign_pages(_cost([0, 1, 3], 4), threshold=3.0)
    assert slots == [0, 1, None, 2]
    assert extras == []


def test_assign_pages_extra_page():
    slots, extras = assign_pages(_cost([0, None, 1, 2], 3), threshold=3.0)
    assert slots == [0, 2, 3]
    assert extras == [1]


def test_assign_pages_rejects_over_threshold():
    cost = _cost([0, 1], 2)
    cost[1, 1] = 5.0  # e.g. a feature penalty: not actually that page
    cost[1, 0] = 5.0
    slots, extras = assign_pages(cost, threshold=3.0)
    assert slots == [0, None]
    assert extras == [1]


def test_assign_pages_identical_pages_keep_scan_order():
    cost = np.full((3, 3), 0.5)
    slots, _ = assign_pages(cost, threshold=3.0)
    assert slots == [0, 1, 2]


def test_is_exam_serial():
    assert is_exam_serial("12681049310132187") == "1268104931013218"
    # A testing-center form's Code39: no valid check character.
    assert is_exam_serial("E82941240129493") is None


def _page(source: str, index: int, serial=None, aztec=None, bubblesheet=False) -> ScannedPage:
    return ScannedPage(
        source=Path(source),
        index=index,
        serial=serial,
        aztec=aztec,
        bubblesheet=bubblesheet,
        image=b"",
        blank=False,
    )


def test_group_exams_by_serial_across_files_and_unbarcoded_file():
    stack1 = [_page("s1.pdf", 0, "1", "v.qns"), _page("s1.pdf", 1, "1"), _page("s1.pdf", 2)]
    stack2 = [_page("s2.pdf", 0, "1")]
    moses = [_page("m.pdf", 0), _page("m.pdf", 1, aztec="w.qns")]
    exams, unassigned = group_exams(
        {Path("s1.pdf"): stack1, Path("s2.pdf"): stack2, Path("m.pdf"): moses},
        {Path("s1.pdf"): "a" * 64, Path("s2.pdf"): "b" * 64, Path("m.pdf"): "c" * 64},
    )
    by_key = {e.key: e for e in exams}
    assert set(by_key) == {"serial:1", "file:" + "c" * 16}
    assert len(by_key["serial:1"].pages) == 3
    assert by_key["file:" + "c" * 16].label == "m.pdf"
    assert by_key["file:" + "c" * 16].pages == moses
    assert unassigned == [stack1[2]]


def test_group_exams_splits_unbarcoded_file_at_covers():
    # A leading page without a cover, then two exams back to back.
    pages = [
        _page("x.pdf", 0),
        _page("x.pdf", 1, aztec="w.qns"),
        _page("x.pdf", 2),
        _page("x.pdf", 3, aztec="w.qns"),
        _page("x.pdf", 4),
    ]
    exams, unassigned = group_exams({Path("x.pdf"): pages}, {Path("x.pdf"): "d" * 64})
    assert unassigned == []
    assert [(e.key, e.label) for e in exams] == [
        ("file:" + "d" * 16 + ":1", "x-1.pdf"),
        ("file:" + "d" * 16 + ":2", "x-2.pdf"),
    ]
    assert exams[0].pages == pages[:3]
    assert exams[1].pages == pages[3:]
    assert all(hold_reason(e, {}) is None for e in exams)


def _noisy_stack(n_exams: int, length: int, covers_read: set[int], bubble_at: int = 2):
    """Exams of ``length`` pages back to back; only the covers of exams in ``covers_read`` read."""
    return [
        _page(
            "n.pdf",
            i,
            aztec="v.qns" if i % length == 0 and i // length in covers_read else None,
            bubblesheet=i % length == bubble_at,
        )
        for i in range(n_exams * length)
    ]


def test_group_exams_splits_noisy_stack_at_bubblesheets():
    # Three 5-page exams; only the first cover read; bubblesheets on pages 2, 7, 12.
    pages = _noisy_stack(3, 5, {0})
    exams, unassigned = group_exams({Path("n.pdf"): pages}, {Path("n.pdf"): "e" * 64})
    assert unassigned == []
    assert [e.pages for e in exams] == [pages[0:5], pages[5:10], pages[10:15]]
    assert exams[0].warnings == []
    assert "bubblesheet on page 8" in exams[1].warnings[0]
    assert "bubblesheet on page 13" in exams[2].warnings[0]
    assert all(e.version_hint == "v.qns" for e in exams)


def test_group_exams_noisy_stack_mixed_covers():
    # Covers of exams 0 and 2 read, 1 and 3 not: cover splits stay, the others come from bubblesheets.
    pages = _noisy_stack(4, 5, {0, 2})
    starts, notes = unbarcoded_starts(pages)
    assert starts == [0, 5, 10, 15]
    assert sorted(notes) == [5, 15]


def test_group_exams_without_any_cover_stays_one_exam():
    pages = _noisy_stack(3, 5, set())
    exams, _ = group_exams({Path("n.pdf"): pages}, {Path("n.pdf"): "e" * 64})
    assert len(exams) == 1 and exams[0].version_hint is None


def test_group_exams_no_hint_when_covers_disagree():
    pages = _noisy_stack(3, 5, {0, 1})
    pages[5].aztec = "w.qns"
    exams, _ = group_exams({Path("n.pdf"): pages}, {Path("n.pdf"): "e" * 64})
    assert len(exams) == 3
    assert all(e.version_hint is None for e in exams)


def test_hold_reason():
    barcoded = Exam(key="serial:1", label="1", pages=[_page("s.pdf", 0, "1", "v.qns")])
    assert hold_reason(barcoded, {}) is None
    assert "batch B1" in hold_reason(barcoded, {"serial:1": "B1"})

    moses = Exam(key="file:abc", label="m.pdf", pages=[_page("m.pdf", 0, aztec="w.qns")])
    # Another unbarcoded exam of the same version is emitted, with a warning.
    assert hold_reason(moses, {}) is None
    assert rescan_warning(moses, {}) is None
    assert "rescan" in rescan_warning(moses, {"w": "B1"})
    assert rescan_warning(barcoded, {"v": "B1"}) is None


def test_forget_batch(tmp_path):
    write_ledger(
        tmp_path / "processed_files.csv",
        ["batch", "file", "sha256", "pages"],
        [{"batch": "B1", "file": "a", "sha256": "x", "pages": 1},
         {"batch": "B2", "file": "b", "sha256": "y", "pages": 1}],
    )  # fmt: skip
    (tmp_path / "B2").mkdir()
    forget_batch(tmp_path, "B2")
    assert [r["batch"] for r in read_ledger(tmp_path / "processed_files.csv")] == ["B1"]
    assert not (tmp_path / "B2").exists()


ROWS = [
    {"exam": "*", "netid": "mab10389", "name": "M B", "version": "21A 1100"},
    {"exam": "ch* final", "netid": "alt9145", "name": "A T R", "version": "21A 1100"},
    {"exam": "final", "netid": "zz1", "name": "Z", "version": "1100"},
]


def test_base_version_first_existing_candidate():
    assert base_version("ch6-alt9145.qns", ROWS, {"ch6-21A", "ch6-1100"}) == (
        "alt9145",
        "ch6-21A",
    )


def test_base_version_falls_through_to_next_candidate():
    assert base_version("ch6-mab10389.qns", ROWS, {"ch6-1100"}) == ("mab10389", "ch6-1100")


def test_base_version_no_existing_candidate():
    assert base_version("ch6-mab10389.qns", ROWS, set()) == ("mab10389", None)


def test_base_version_exam_glob_must_match():
    assert base_version("ch6-zz1.qns", ROWS, {"ch6-1100"}) is None


def test_base_version_unknown_netid_or_regular_version():
    assert base_version("ch6-xy123.qns", ROWS, {"ch6-21A"}) is None
    assert base_version("ch6-21A.qns", ROWS, {"ch6-21A"}) is None


def test_personalize_sets_key_and_version():
    exam = Exam(key="file:abc", label="m.pdf", pages=[_page("m.pdf", 0, aztec="ch6-alt9145.qns")])
    personalize(exam, ROWS, {"ch6-21A"})
    assert exam.key == "netid:ch6:alt9145"
    assert (exam.netid, exam.form, exam.version) == ("alt9145", "ch6-alt9145", "ch6-21A")
    # A rescan of the same student's exam is held by its key.
    assert "already emitted" in hold_reason(exam, {"netid:ch6:alt9145": "B1"})


# ---------------------------------------------------------------------------
# Gradescope submission exports
# ---------------------------------------------------------------------------

import itertools  # noqa: E402
import zipfile  # noqa: E402

import cv2  # noqa: E402
import pymupdf  # noqa: E402
import zxingcpp  # noqa: E402

from coursedata.dataset import artifacts  # noqa: E402
from coursedata.dataset.artifacts import (  # noqa: E402
    ExportSubmission,
    Template,
    duplicate_reason,
    read_export,
    register_bubblesheet,
    resolve_export_versions,
    stamp_bubblesheet,
)

METADATA = """---
101.pdf:
  :submitters:
  - :name: Ada Lovelace
    :sid: N12345678
    :email: al123@nyu.edu
  :created_at: 2026-10-15 17:00:00.000000000 -04:00
  :score: 0.0
  :original_filename: 2026101517.pdf
22.pdf:
  :submitters:
  - :name: Alan Turing
    :sid: N87654321
    :email: amt4@nyu.edu
  :original_filename: t1-A.pdf
"""


def _png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def _aztec(text: str) -> np.ndarray:
    try:
        return np.array(
            zxingcpp.write_barcode_to_image(
                zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.Aztec), scale=8
            )
        )
    except AttributeError:  # older zxing-cpp
        return np.array(zxingcpp.write_barcode(zxingcpp.BarcodeFormat.Aztec, text, 200, 200))


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Template:
    """A two-page template: a cover (Aztec + Name/NetID boxes) and a bubblesheet (ArUco + Name/ID)."""
    path = tmp_path_factory.mktemp("templates") / "t1-A.qns.pdf"
    doc = pymupdf.open()
    cover = doc.new_page(width=612, height=792)
    cover.insert_image(pymupdf.Rect(450, 40, 560, 150), stream=_png(_aztec("t1-A.qns")))
    # Use the configured labels: a project may override them (e.g. 0120 labels the ID box "NetID").
    for y, label in ((200, artifacts.COVER_LABELS["name"]), (260, artifacts.COVER_LABELS["id"])):
        cover.draw_rect(pymupdf.Rect(72, y, 540, y + 40), color=(0, 0, 0), width=1)
        cover.insert_text((78, y + 24), label, fontsize=12)
    bubble = doc.new_page(width=612, height=792)
    dictionary = cv2.aruco.getPredefinedDictionary(artifacts.ARUCO_DICT)
    for i, (x, y) in enumerate(((36, 36), (516, 36), (516, 696), (36, 696))):
        marker = cv2.copyMakeBorder(
            cv2.aruco.generateImageMarker(dictionary, i, 120), 12, 12, 12, 12,
            cv2.BORDER_CONSTANT, value=255,
        )  # fmt: skip
        bubble.insert_image(pymupdf.Rect(x, y, x + 60, y + 60), stream=_png(marker))
    for y, label in (
        (150, artifacts.BUBBLESHEET_LABELS["name"]),
        (210, artifacts.BUBBLESHEET_LABELS["id"]),
    ):
        bubble.draw_rect(pymupdf.Rect(72, y, 540, y + 40), color=(0, 0, 0), width=1)
        bubble.insert_text((78, y + 24), label, fontsize=12)
    doc.save(path)
    return Template.load(path, "t1-A.qns")


def _bubblesheet_page(template: Template, quarter_turns: int = 0, rotation: int = 0):
    """A 'scan' of the blank bubblesheet: its image turned ``quarter_turns`` times, shown with
    /Rotate ``rotation``."""
    img = np.ascontiguousarray(np.rot90(template.bubblesheet_img, quarter_turns))
    doc = pymupdf.open()
    page = doc.new_page(width=img.shape[1] * 72 / artifacts.DPI, height=img.shape[0] * 72 / artifacts.DPI)
    page.insert_image(page.rect, stream=_png(img))
    page.set_rotation(rotation)
    return doc, page


def _box_ink(page, template: Template, key: str) -> np.ndarray:
    registered, _ = register_bubblesheet(artifacts.to_gray(page), template)
    return artifacts.new_ink(registered, template.bubblesheet_img, template.bubblesheet_boxes[key])


def test_stamp_bubblesheet_types_only_in_blank_boxes(template):
    doc, page = _bubblesheet_page(template)
    id_area = template.bubblesheet_boxes["id"].writing_area
    page.insert_text((id_area.x0 + 10, id_area.y0 + 24), "scribble", fontsize=14)  # student's ink
    filled, warnings = stamp_bubblesheet(page, template, {"name": "Ada Lovelace", "id": "al123"})
    assert filled == {"name": True, "id": False}
    assert warnings == []
    name_area = template.bubblesheet_boxes["name"].writing_area
    words = [w[4] for w in page.get_text("words") if pymupdf.Rect(w[:4]).intersects(name_area)]
    assert words == ["Ada", "Lovelace"]


def test_stamp_bubblesheet_without_markers(template):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    filled, warnings = stamp_bubblesheet(page, template, {"name": "Ada"})
    assert filled == {}
    assert "markers not found" in warnings[0]


def test_stamp_bubblesheet_upright_in_any_orientation(template):
    _, ref_page = _bubblesheet_page(template)
    stamp_bubblesheet(ref_page, template, {"name": "Ada Lovelace"})
    ref = _box_ink(ref_page, template, "name")
    ry, rx = np.nonzero(ref)
    ref_crop = ref[ry.min() : ry.max() + 1, rx.min() : rx.max() + 1].astype(np.float32)
    for turns, rotation in itertools.product(range(4), (0, 90, 180, 270)):
        _, page = _bubblesheet_page(template, turns, rotation)
        filled, _ = stamp_bubblesheet(page, template, {"name": "Ada Lovelace"})
        assert filled["name"], (turns, rotation)
        mask = _box_ink(page, template, "name")
        ys, xs = np.nonzero(mask)
        crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
        # Same extent as upright text (not wrapped or sideways)...
        assert abs(crop.shape[1] - ref_crop.shape[1]) < 30 and abs(crop.shape[0] - ref_crop.shape[0]) < 15
        # ...and matches it better than its upside-down image does.
        h, w = min(crop.shape[0], ref_crop.shape[0]), min(crop.shape[1], ref_crop.shape[1])
        same = (crop[:h, :w] * ref_crop[:h, :w]).sum()
        flipped = (crop[::-1, ::-1][:h, :w] * ref_crop[:h, :w]).sum()
        assert same > flipped, (turns, rotation)


def _write_export(folder: Path) -> None:
    folder.mkdir()
    (folder / "submission_metadata.yml").write_text(METADATA)
    for name in ("101.pdf", "22.pdf"):
        doc = pymupdf.open()
        doc.new_page()
        doc.save(folder / name)


def test_read_export_folder_and_zip(tmp_path):
    folder = tmp_path / "assignment_9_export"
    _write_export(folder)
    subs = read_export(folder)
    assert [s.submission_id for s in subs] == ["22", "101"]  # numeric order
    ada = subs[1]
    assert (ada.name, ada.email, ada.sid, ada.netid) == ("Ada Lovelace", "al123@nyu.edu", "N12345678", "al123")
    assert ada.key == "submission:101"
    assert ada.file == "assignment_9_export/101.pdf"
    assert ada.pdf.startswith(b"%PDF")
    assert ada.stamp_values() == {"name": "Ada Lovelace", "id": "al123"}

    zipped = tmp_path / "zips" / "assignment_9_export.zip"
    zipped.parent.mkdir()
    with zipfile.ZipFile(zipped, "w") as zf:
        for f in folder.iterdir():
            zf.write(f, f"assignment_9_export/{f.name}")
    assert [s.submission_id for s in read_export(zipped)] == ["22", "101"]
    assert artifacts.export_sources(zipped.parent) == [zipped]
    assert artifacts.export_sources(tmp_path) == [folder]


def test_read_export_rejects_group_submissions(tmp_path):
    folder = tmp_path / "assignment_9_export"
    _write_export(folder)
    text = METADATA.replace(
        "    :email: al123@nyu.edu\n",
        "    :email: al123@nyu.edu\n  - :name: Bo\n    :sid: N1\n    :email: bo1@nyu.edu\n",
    )
    (folder / "submission_metadata.yml").write_text(text)
    with pytest.raises(ValueError, match="2 submitters"):
        read_export(folder)


def _sub(export: str, sid: str, aztecs: list) -> ExportSubmission:
    return ExportSubmission(
        export=export, submission_id=sid, pdf=b"", name="", email="x@nyu.edu", sid="",
        original_filename="", aztecs=aztecs,
    )  # fmt: skip


def test_resolve_export_versions():
    rows = [{"exam": "ch6", "netid": "ak1", "name": "", "version": "16B 21A"}]
    existing = {"ch6-21A", "ch6-21B", "ch6-ak1"}
    subs = [
        _sub("e1", "1", [None, "ch6-21A.qns"]),
        _sub("e1", "2", [None, None]),  # no cover: takes the export's version
        _sub("e1", "3", ["ch6-ak1.qns"]),  # personalized: its base version
        _sub("e2", "4", [None]),  # no cover anywhere in its export
    ]
    resolve_export_versions(subs, rows, existing)
    assert [s.version for s in subs] == ["ch6-21A", "ch6-21A", "ch6-21A", None]
    assert "no readable cover" in subs[1].warnings[0]
    assert subs[3].skipped and not subs[0].skipped


def test_duplicate_reason():
    sub = _sub("e1", "1", [])
    sub.original_filename = "ch6-21A.pdf"
    assert "batch b1" in duplicate_reason(sub, {"ch6-21A": "b1"})
    sub.original_filename = "20261015171803575.pdf"
    assert duplicate_reason(sub, {"ch6-21A": "b1"}) is None


def test_output_stem():
    assert artifacts.output_stem("ch6-16A", "2026-10-17T1513") == "ch6-16A-2026-10-17T1513"
    assert (
        artifacts.output_stem("ch6-16A", "2026-10-17T1513-2", "bubblesheets")
        == "ch6-16A-bubblesheets-2026-10-17T1513-2"
    )


def test_duplicate_reason_stamped():
    sub = _sub("e1", "1", [])
    stems = {"ch6-21A": "b1", artifacts.output_stem("ch6-21A", "b1"): "b1"}
    sub.original_filename = "ch6-21A-b1.pdf"
    assert "batch b1" in duplicate_reason(sub, stems)
    sub.original_filename = "ch6-21A-bubblesheets-b1.pdf"
    assert duplicate_reason(sub, stems) is None


def test_is_testing_center_form():
    assert is_testing_center_form(["E12740317416842"])
    assert not is_testing_center_form(["12681048811054017"])  # an exam serial
    assert not is_testing_center_form([])


def _form_page(index, form=False, ink=0.0, **kw):
    p = _page("aim.pdf", index, **kw)
    p.form, p.ink = form, ink
    return p


def test_mark_form_backs_drops_nearly_blank_back_only():
    pages = [_form_page(0, form=True, ink=0.05), _form_page(1, ink=0.001), _form_page(2, ink=0.001, aztec="v.qns")]
    mark_form_backs(pages)
    assert [p.blank for p in pages] == [False, True, False]
    assert "back of the testing-center form" in pages[1].warnings[0]

    written = [_form_page(0, form=True), _form_page(1, ink=0.01)]  # something written on the back
    mark_form_backs(written)
    assert not written[1].blank


def test_marked_fraction_ignores_scanner_border_and_streaks():
    page = np.full((2200, 1700), 255, np.uint8)
    page[:, :60] = 0  # dark scanner background along one side
    page[300:1800, 900:903] = 180  # a faint vertical streak
    assert marked_fraction(page) < 0.0005
    for x in range(400, 900, 25):  # some pen strokes
        page[1000:1040, x : x + 5] = 0
    assert marked_fraction(page) > 0.0005


@pytest.mark.parametrize(
    "name,expected",
    [
        ("(11057CN) E12740317416842.pdf", True),
        ("(1105HTZ) E37384878634187_compressed.pdf", True),
        ("20261105124255001.pdf", False),
        ("Bethi_Vedh.pdf", False),
    ],
)
def test_testing_center_file_names(name, expected):
    assert bool(re.fullmatch(TESTING_CENTER_FILE, name)) is expected


# ---------------------------------------------------------------------------
# Bubblesheets whose markers scanned as solid squares
# ---------------------------------------------------------------------------

MARK = (900, 1200)  # (x, y) of a filled-in "bubble" on the synthetic scan, in template pixels


def _solid_scan(template: Template, quarter_turns: int = 0) -> np.ndarray:
    """The template bubblesheet with each marker printed solid, a mark, a slight tilt, and blur."""
    img = template.bubblesheet_img.copy()
    for corners in template.bubblesheet_anchor.values():
        x0, y0 = corners.min(axis=0).astype(int)
        x1, y1 = corners.max(axis=0).astype(int)
        img[y0 : y1 + 1, x0 : x1 + 1] = 0
    cv2.circle(img, MARK, 12, 0, -1)
    h, w = img.shape
    tilt = cv2.getRotationMatrix2D((w / 2, h / 2), 1.5, 1.0)
    img = cv2.warpAffine(img, tilt, (w, h), borderValue=255)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return np.ascontiguousarray(np.rot90(img, quarter_turns))


def test_detect_solid_markers(template):
    scan = _solid_scan(template)
    assert artifacts.detect_bubblesheet_markers(scan) == {}
    found = artifacts.detect_solid_markers(scan)
    assert found is not None and set(found) == set(artifacts.CORNERS)
    assert found["tl"][:, 0].mean() < found["tr"][:, 0].mean()
    assert found["tl"][:, 1].mean() < found["bl"][:, 1].mean()
    # A clean bubblesheet's markers are patterned, not solid; a blank page has none.
    assert artifacts.detect_solid_markers(template.bubblesheet_img) is None
    assert artifacts.detect_solid_markers(np.full_like(scan, 255)) is None


def test_detect_solid_markers_needs_all_four_corners(template):
    scan = _solid_scan(template)
    h, w = scan.shape
    s = int(artifacts.SOLID_MARKER_CORNER * min(h, w))
    scan[h - s :, w - s :] = 255
    assert artifacts.detect_solid_markers(scan) is None


@pytest.mark.parametrize("quarter_turns", [0, 2])
def test_restore_solid_markers(template, quarter_turns):
    restored = artifacts.restore_solid_markers(_solid_scan(template, quarter_turns), template)
    assert restored is not None and restored.shape == template.bubblesheet_img.shape
    assert set(artifacts.detect_bubblesheet_markers(restored)) == artifacts.BUBBLESHEET_MARKER_IDS
    x, y = MARK
    assert restored[y - 4 : y + 5, x - 4 : x + 5].mean() < 80  # the mark, upright and in place
    registered, _ = register_bubblesheet(restored, template)
    assert np.abs(registered.astype(int) - restored.astype(int)).mean() < 2  # already registered


def test_scan_stack_flags_solid_marker_bubblesheet(template, tmp_path):
    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    for img in (_solid_scan(template), template.bubblesheet_img, np.full_like(template.bubblesheet_img, 255)):
        page = doc.new_page(width=612, height=792)
        page.insert_image(page.rect, stream=_png(img))
    doc.save(path)
    pages = artifacts.scan_stack(path)
    assert [(p.bubblesheet, p.solid_markers) for p in pages] == [(True, True), (True, False), (False, False)]


def test_serial_version():
    table = {r"12681043312172\d\d": "final-17B", r"12681043312173\d\d": "final-17C"}
    assert serial_version("1268104331217216", table) == "final-17B"
    assert serial_version("1268104331217306", table) == "final-17C"
    assert serial_version("1268104331217401", table) is None
    assert serial_version("12681043312172160", table) is None  # full match only
    # Overlapping patterns that disagree give no answer rather than a guess.
    assert serial_version("1268104331217216", {**table, r"1268\d+": "final-17D"}) is None


def test_apply_file_cover():
    table = {"(1) E1.pdf": "final-x.qns"}
    exam = Exam(key="file:abc", label="(1) E1.pdf", pages=[])
    apply_file_cover(exam, table)
    assert exam.cover_versions == ["final-x.qns"] and exam.warnings
    other = Exam(key="file:def", label="(2) E2.pdf", pages=[])
    apply_file_cover(other, table)
    assert other.cover_versions == [] and not other.warnings
    barcoded = Exam(key="serial:1", label="(1) E1.pdf", pages=[])
    apply_file_cover(barcoded, table)
    assert barcoded.cover_override is None


def test_apply_page_serials():
    def page(index, serial, warnings=()):
        return ScannedPage(
            source=Path("scan.pdf"), index=index, serial=serial, aztec=None,
            bubblesheet=False, image=b"", blank=False, warnings=list(warnings),
        )

    unread, misread, fine, other = page(0, None), page(1, "1229"), page(2, "1115"), page(3, None)
    table = {"scan.pdf:1": "1113", "scan.pdf:2": "1115", "scan.pdf:3": "1115", "other.pdf:4": "9"}
    apply_page_serials([unread, misread, fine, other], table)
    assert unread.serial == "1113" and unread.warnings == ["serial 1113 set by page_serials"]
    assert misread.serial == "1115" and misread.warnings == ["serial 1115 set by page_serials (read 1229)"]
    assert fine.serial == "1115" and not fine.warnings  # already right: untouched
    assert other.serial is None and not other.warnings  # another file's page 4
