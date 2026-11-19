from datetime import datetime
import json

import pytest
import typer

from coursedata.dataset import polleverywhere

pytest.importorskip("edubag.polleverywhere.client")
from edubag.polleverywhere.client import Folder, Poll  # noqa: E402

UPDATED = datetime.fromisoformat("2026-09-03T13:03:11-05:00")


def _poll(id, results_count=5, updated_at=UPDATED):
    return Poll(id=id, type="multiple_choice_poll", title=f"Q{id}", group_id=1,
                results_count=results_count, updated_at=updated_at)


def test_fetch_reason(tmp_path):
    csv_path = tmp_path / "1.csv"
    reason = polleverywhere._fetch_reason
    poll = _poll(1)
    assert reason(_poll(1, results_count=0), None, csv_path, True) is None
    assert reason(poll, None, csv_path, False) == "new"

    entry = {"results_count": 5, "updated_at": UPDATED.isoformat()}
    assert reason(poll, entry, csv_path, False) == "new"  # CSV missing
    csv_path.write_text("x")
    assert reason(poll, entry, csv_path, False) is None
    assert reason(poll, entry, csv_path, True) == "forced"
    assert reason(_poll(1, results_count=6), entry, csv_path, False) == "changed"
    assert reason(_poll(1, updated_at=datetime(2026, 9, 4)), entry, csv_path, False) == "changed"


class FakeClient:
    polls: list[Poll] = []
    fail: set[int] = set()

    def __init__(self):
        self.downloads = []

    def resolve_folder(self, spec):
        return Folder(id=1, name="Course", path="Course")

    def list_polls(self, folder):
        return self.polls

    def download_responses(self, polls, runs="all"):
        FakeClient.last = (dict(polls), runs)
        results = {}
        for poll, dest in polls.items():
            if poll.id in self.fail:
                results[poll.id] = RuntimeError("boom")
            else:
                dest.write_text("First name\nA\n")
                results[poll.id] = None
        return results


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(polleverywhere, "PollEverywhereClient", FakeClient)
    monkeypatch.setattr(polleverywhere, "POLLEVERYWHERE_AVAILABLE", True)
    monkeypatch.setattr(
        polleverywhere, "POLLEVERYWHERE_CONFIG", {"responses": {"folders": ["Course"], "runs": "current"}}
    )
    FakeClient.polls = [_poll(1), _poll(2, results_count=0), _poll(3)]
    FakeClient.fail = set()
    return FakeClient


def test_downloads_then_skips_unchanged(fake, tmp_path):
    polleverywhere._responses_impl(output_dir=tmp_path)
    folder = tmp_path / "1"
    assert sorted(p.name for p in folder.glob("*.csv")) == ["1.csv", "3.csv"]
    assert FakeClient.last[1] == "current"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert set(manifest) == {"1", "3"}
    assert manifest["1"]["results_count"] == 5
    assert len(json.loads((folder / "polls.json").read_text())) == 3

    FakeClient.last = None
    polleverywhere._responses_impl(output_dir=tmp_path)
    assert FakeClient.last is None  # nothing changed, nothing downloaded

    FakeClient.polls = [_poll(1, results_count=9), _poll(2, results_count=0), _poll(3)]
    polleverywhere._responses_impl(output_dir=tmp_path)
    assert [p.id for p in FakeClient.last[0]] == [1]


def test_poll_filter_and_runs_override(fake, tmp_path):
    polleverywhere._responses_impl(output_dir=tmp_path, poll=[3], runs="all")
    assert [p.id for p in FakeClient.last[0]] == [3]
    assert FakeClient.last[1] == "all"


def test_failed_poll_is_retried_and_exits_nonzero(fake, tmp_path):
    FakeClient.fail = {3}
    with pytest.raises(typer.Exit):
        polleverywhere._responses_impl(output_dir=tmp_path)
    manifest = json.loads((tmp_path / "1" / "manifest.json").read_text())
    assert set(manifest) == {"1"}

    FakeClient.fail = set()
    polleverywhere._responses_impl(output_dir=tmp_path)
    assert [p.id for p in FakeClient.last[0]] == [3]


def test_list_only_downloads_nothing(fake, tmp_path, capsys):
    FakeClient.last = None
    polleverywhere._responses_impl(output_dir=tmp_path, list_only=True)
    assert FakeClient.last is None
    out = capsys.readouterr().out
    assert "new" in out and "no responses" in out
    assert not (tmp_path / "1").exists()


def test_unconfigured(monkeypatch):
    monkeypatch.setattr(polleverywhere, "POLLEVERYWHERE_CONFIG", {})
    polleverywhere._responses_impl(quiet_if_unconfigured=True)  # bare `get`: no error
    with pytest.raises(typer.Exit):
        polleverywhere._responses_impl()
