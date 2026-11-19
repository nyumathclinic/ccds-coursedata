"""Poll Everywhere CLI commands for ``dataset get polleverywhere``.

``responses`` saves each poll's participant responses (one row per student: name,
email, response, time received, response method) for every poll in the folders
listed in ``[tool.coursedata.polleverywhere.responses].folders``::

    data/raw/polleverywhere/responses/<folder id>/
        <poll id>.csv     participant report for that poll
        polls.json        the folder's polls (id, type, title, results_count, ...)
        manifest.json     what was fetched when, so reruns skip unchanged polls

A poll is downloaded again only when its response count or last-edit time
changes (or with ``--force``). Poll Everywhere login needs Duo MFA, so this uses
the session saved by ``edubag polleverywhere authenticate`` and never logs in itself.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Annotated, Optional

from loguru import logger
import typer

try:
    from edubag.polleverywhere import poll_to_dict
    from edubag.polleverywhere.client import Client as PollEverywhereClient

    POLLEVERYWHERE_AVAILABLE = True
except ImportError:
    POLLEVERYWHERE_AVAILABLE = False

from coursedata.config import POLLEVERYWHERE_CONFIG, RAW_DATA_DIR
from ._utils import _write_json

app = typer.Typer(help="Fetch data from Poll Everywhere.")

_AUTH_HINT = "Run `edubag polleverywhere authenticate` to log in again."


def _responses_config() -> dict:
    return POLLEVERYWHERE_CONFIG.get("responses", {}) or {}


def _fetch_reason(poll, entry: Optional[dict], csv_path: Path, force: bool) -> Optional[str]:
    """Why a poll's responses should be (re)downloaded, or None if they are up to date."""
    if poll.results_count == 0:
        return None
    if force:
        return "forced"
    if entry is None or not csv_path.exists():
        return "new"
    updated = poll.updated_at.isoformat() if poll.updated_at else None
    if entry.get("results_count") != poll.results_count or entry.get("updated_at") != updated:
        return "changed"
    return None


def _responses_impl(
    output_dir: Optional[Path] = None,
    folder: Optional[list[str]] = None,
    poll: Optional[list[int]] = None,
    force: bool = False,
    list_only: bool = False,
    runs: Optional[str] = None,
    quiet_if_unconfigured: bool = False,
) -> None:
    """Core implementation for fetching Poll Everywhere responses."""
    folders = [str(f) for f in (folder or _responses_config().get("folders", []))]
    if not folders:
        message = (
            "No Poll Everywhere folders configured. Set "
            "tool.coursedata.polleverywhere.responses.folders in pyproject.toml or pass --folder."
        )
        if quiet_if_unconfigured:
            logger.info(message)
            return
        logger.error(message)
        raise typer.Exit(code=1)

    if not POLLEVERYWHERE_AVAILABLE:
        logger.error("edubag Poll Everywhere module is not available. Cannot fetch responses.")
        raise typer.Exit(code=1)

    runs = runs or _responses_config().get("runs", "all")
    if output_dir is None:
        output_dir = RAW_DATA_DIR / "polleverywhere" / "responses"
    selected = set(poll or [])
    client = PollEverywhereClient()

    failed = 0
    for spec in folders:
        try:
            target = client.resolve_folder(spec)
            polls = client.list_polls(target.id)
        except Exception as e:
            logger.error(f"Failed to list Poll Everywhere folder {spec!r}: {e}")
            if "Authentication" in str(e) or "authenticate" in str(e):
                logger.error(_AUTH_HINT)
            raise typer.Exit(code=1)

        folder_dir = output_dir / str(target.id)
        manifest_path = folder_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if not list_only:
            _write_json(folder_dir / "polls.json", [poll_to_dict(p) for p in polls])

        to_fetch = {}
        for p in polls:
            if selected and p.id not in selected:
                continue
            csv_path = folder_dir / f"{p.id}.csv"
            reason = _fetch_reason(p, manifest.get(str(p.id)), csv_path, force)
            if list_only:
                status = reason or ("no responses" if p.results_count == 0 else "up to date")
                typer.echo(f"{target.id}  {p.id}  {status:>12}  {p.results_count:>4}  {p.title[:60]}")
            elif reason:
                to_fetch[p] = csv_path

        if list_only:
            continue
        if not to_fetch:
            logger.info(f"{target.path}: all {len(polls)} poll(s) up to date.")
            continue

        logger.info(
            f"{target.path}: downloading responses for {len(to_fetch)} of {len(polls)} poll(s) "
            f"({runs} runs) to '{folder_dir}'"
        )
        try:
            results = client.download_responses(to_fetch, runs=runs)
        except Exception as e:
            logger.error(f"Failed to download Poll Everywhere responses: {e}")
            if "Authentication" in str(e):
                logger.error(_AUTH_HINT)
            raise typer.Exit(code=1)

        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for p in to_fetch:
            error = results.get(p.id)
            if error is not None:
                failed += 1
                logger.error(f"Poll {p.id} ({p.title[:60]}): {error}")
                continue
            manifest[str(p.id)] = {
                "title": p.title,
                "results_count": p.results_count,
                "updated_at": p.updated_at.isoformat() if p.updated_at else None,
                "runs": runs,
                "fetched_at": fetched_at,
            }
        _write_json(manifest_path, manifest)

    if failed:
        logger.error(f"{failed} poll(s) could not be downloaded.")
        raise typer.Exit(code=1)
    if not list_only:
        logger.success("Poll Everywhere responses fetched successfully.")


def run_all(headless: bool = True) -> None:
    """Run all Poll Everywhere fetch commands (``headless`` is unused: no browser needed)."""
    _responses_impl(quiet_if_unconfigured=True)


@app.callback(invoke_without_command=True)
def polleverywhere_callback(ctx: typer.Context) -> None:
    """Fetch all Poll Everywhere data. Run without a subcommand to fetch everything."""
    if ctx.invoked_subcommand is None:
        run_all()


@app.command()
def responses(
    output_dir: Annotated[
        Optional[Path],
        typer.Option(help="Output directory (default: data/raw/polleverywhere/responses)"),
    ] = None,
    folder: Annotated[
        Optional[list[str]],
        typer.Option(help="Folder id, name, or path; overrides the configured folders (repeatable)"),
    ] = None,
    poll: Annotated[
        Optional[list[int]], typer.Option(help="Only these poll ids (repeatable)")
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Download even polls whose responses haven't changed")
    ] = False,
    list_only: Annotated[
        bool, typer.Option("--list", help="Show what would be downloaded, and download nothing")
    ] = False,
    runs: Annotated[
        Optional[str],
        typer.Option(help="'all' runs or only the 'current' one (default: config, else 'all')"),
    ] = None,
) -> None:
    """Download participant responses for every poll in the configured folders."""
    _responses_impl(
        output_dir=output_dir,
        folder=folder,
        poll=poll,
        force=force,
        list_only=list_only,
        runs=runs,
    )
