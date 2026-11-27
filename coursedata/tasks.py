from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Optional
import json
import os
import re
import shutil
import subprocess
import time
from urllib.parse import urlparse

import keyring
import pandas as pd
from loguru import logger
import typer

try:
    from edubag.gradescope.client import GradescopeClient
    try:
        from edubag.gradescope import add_sections_to_roster_from_brightspace
        GRADESCOPE_SECTIONS_AVAILABLE = True
    except ImportError:
        GRADESCOPE_SECTIONS_AVAILABLE = False
    EDUBAG_AVAILABLE = True
except ImportError:
    EDUBAG_AVAILABLE = False
    GRADESCOPE_SECTIONS_AVAILABLE = False

try:
    from edubag.brightspace.client import BrightspaceClient
    BRIGHTSPACE_AVAILABLE = True
except ImportError:
    BRIGHTSPACE_AVAILABLE = False

try:
    from edubag.polleverywhere.client import Client as PollEverywhereClient
    POLLEVERYWHERE_AVAILABLE = True
except ImportError:
    POLLEVERYWHERE_AVAILABLE = False

try:
    from edubag.webassign.client import WebAssignClient
    WEBASSIGN_AVAILABLE = True
except ImportError:
    WEBASSIGN_AVAILABLE = False

from coursedata.config import (
    COURSE_NAME,
    TERM_NAME,
    DAILY_CONFIG,
    ENGAGEMENT_CONFIG,
    GRADESCOPE_CONFIG,
    POLLEVERYWHERE_CONFIG,
    WEBASSIGN_CONFIG,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
)

app = typer.Typer()

TODAY = date.today().isoformat()


def _get_password(service: str, username: str) -> Optional[str]:
    """
    Get password from macOS Keychain.

    First tries to retrieve as an internet password (more common for web services),
    then falls back to generic password if not found.
    """
    try:
        result = subprocess.run(
            ["security", "find-internet-password", "-s", service, "-a", username, "-w"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except Exception:
        pass

    return keyring.get_password(service, username)


def _normalize_course_id(value: str) -> str:
    value = value.strip()
    if value.isdigit():
        return value

    parsed = urlparse(value)
    text = parsed.path or value
    match = re.findall(r"\d+", text)
    if match:
        return match[-1]

    return value


def _call_with_headless(func, *args, headless: bool = True, **kwargs):
    try:
        return func(*args, headless=headless, **kwargs)
    except TypeError:
        return func(*args, **kwargs)


def _add_sections_to_roster(roster_path: Path, gradebook_path: Path, output_path: Path) -> Path:
    """Add section information to roster from Brightspace gradebook.
    
    Args:
        roster_path: Path to Gradescope roster CSV
        gradebook_path: Path to Brightspace gradebook CSV
        output_path: Path where output should be saved
        
    Returns:
        Path to the output file with sections added
    """
    result = add_sections_to_roster_from_brightspace(
        roster_csv=roster_path,
        brightspace_csv=gradebook_path,
        output_csv=output_path,
    )
    # The function returns the output path or None
    if result is None:
        return output_path
    # Handle case where result is a list (extract first element)
    if isinstance(result, list):
        return Path(result[0]) if result else output_path
    return Path(result)


def _emails(csv_path: Path) -> set[str]:
    try:
        emails = pd.read_csv(csv_path, usecols=["Email"], dtype=str)["Email"]
    except (ValueError, OSError, pd.errors.ParserError):
        return set()
    return set(emails.dropna().str.strip().str.casefold())


def _find_fallback_gradebook(roster_path: Path, min_overlap: float = 0.5) -> Optional[Path]:
    """Newest saved Brightspace gradebook for the same course as a Gradescope roster.

    Gradebook file names carry the course title but not the Brightspace course ID, and
    several courses share one download directory, so "newest file" can be another
    course's gradebook. Instead, require that most of the roster's students appear in it.
    """
    base_dir = RAW_DATA_DIR / "brightspace" / "gradebooks"
    roster = _emails(roster_path)
    if not base_dir.exists() or not roster:
        return None
    candidates = sorted(base_dir.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in candidates:
        if len(roster & _emails(candidate)) >= min_overlap * len(roster):
            return candidate
    return None


@app.command("sync-gradescope-rosters")
def sync_gradescope_rosters(
    courses: Annotated[
        Optional[list[str]],
        typer.Option(
            help="Overrides the course IDs from pyproject.toml; if omitted, uses tool.coursedata.gradescope.courses",
        ),
    ] = None,
    username: Annotated[
        Optional[str],
        typer.Option(help="Gradescope username; defaults to $GRADESCOPE_USERNAME from environment"),
    ] = None,
    keyring_service: Annotated[
        str,
        typer.Option(help="Keyring service name for Gradescope password storage"),
    ] = "gradescope.com",
):
    """Sync Gradescope rosters for configured courses.

    Reads course IDs from [tool.coursedata.gradescope] in pyproject.toml unless overridden.
    Auth uses $GRADESCOPE_USERNAME and password from the specified keyring service.
    """
    if not EDUBAG_AVAILABLE:
        logger.error("edubag module is not available. Cannot sync Gradescope rosters.")
        raise typer.Exit(code=1)

    configured_courses = GRADESCOPE_CONFIG.get("courses", [])
    course_ids = courses or configured_courses
    if not course_ids:
        logger.error("No Gradescope courses configured. Set tool.coursedata.gradescope.courses in pyproject.toml or pass --courses.")
        raise typer.Exit(code=1)

    # Resolve credentials (do not pass to sync_roster; let edubag handle)
    if not username:
        username = os.getenv("GRADESCOPE_USERNAME")
    if not username:
        logger.warning(
            "GRADESCOPE_USERNAME not found in environment. Set it in .env or pass --username."
        )
    else:
        # Ensure the environment variable is set for any downstream use
        os.environ["GRADESCOPE_USERNAME"] = username
        # Check for a password (.env or Keychain, as edubag's login reads it) and guide setup if missing
        pw = os.getenv("GRADESCOPE_PASSWORD") or keyring.get_password(keyring_service, username)
        if not pw:
            logger.warning(
                f"Password for '{username}' not found in $GRADESCOPE_PASSWORD (.env) or Keychain (service '{keyring_service}'). Set one, e.g.:"
            )
            logger.warning(
                f"security add-generic-password -s {keyring_service} -a {username} -w YOUR_PASSWORD"
            )

    # Iterate and sync
    success = 0
    for cid in course_ids:
        try:
            logger.info(f"Syncing Gradescope roster for course {cid}...")
            # edubag handles auth internally via env/keyring; no kwargs
            client = GradescopeClient()
            client.sync_roster(cid)
            logger.success(f"Roster synced for course {cid}")
            success += 1
        except Exception as e:
            logger.error(f"Failed to sync roster for course {cid}: {e}")

    if success == 0:
        raise typer.Exit(code=1)


@app.command("post-gradescope-grades")
def post_gradescope_grades(
    courses: Annotated[
        Optional[list[str]],
        typer.Option(
            help="Overrides configured courses; otherwise uses post_grades_courses, falling back to courses",
        ),
    ] = None,
    username: Annotated[
        Optional[str],
        typer.Option(help="Gradescope username; defaults to $GRADESCOPE_USERNAME from environment"),
    ] = None,
    keyring_service: Annotated[
        str,
        typer.Option(help="Keyring service name for Gradescope password storage"),
    ] = "gradescope.com",
):
    """Post Gradescope grades to each course's linked LMS (e.g. Brightspace).

    Reads course IDs from post_grades_courses in the Gradescope section of pyproject.toml,
    falling back to courses when that setting is absent, unless overridden with --courses.
    Auth uses $GRADESCOPE_USERNAME and password from the specified keyring service. For each
    course, every assignment/quiz-container with published grades and an LMS resource link
    gets its grades posted; unpublished or unlinked assignments are skipped with a warning.
    """
    if not EDUBAG_AVAILABLE:
        logger.error("edubag module is not available. Cannot post Gradescope grades.")
        raise typer.Exit(code=1)

    configured_courses = GRADESCOPE_CONFIG.get(
        "post_grades_courses", GRADESCOPE_CONFIG.get("courses", [])
    )
    course_ids = courses if courses is not None else configured_courses
    if not course_ids:
        logger.error(
            "No Gradescope courses configured. Set post_grades_courses or courses in "
            "tool.coursedata.gradescope, or pass --courses."
        )
        raise typer.Exit(code=1)

    # Resolve credentials (do not pass to post_all_grades; let edubag handle)
    if not username:
        username = os.getenv("GRADESCOPE_USERNAME")
    if not username:
        logger.warning(
            "GRADESCOPE_USERNAME not found in environment. Set it in .env or pass --username."
        )
    else:
        os.environ["GRADESCOPE_USERNAME"] = username
        pw = os.getenv("GRADESCOPE_PASSWORD") or keyring.get_password(keyring_service, username)
        if not pw:
            logger.warning(
                f"Password for '{username}' not found in $GRADESCOPE_PASSWORD (.env) or Keychain (service '{keyring_service}'). Set one, e.g.:"
            )
            logger.warning(
                f"security add-generic-password -s {keyring_service} -a {username} -w YOUR_PASSWORD"
            )

    # Iterate and post; a course only counts as failed if it raised outright, not for
    # ordinary per-assignment skips (unpublished / not LMS-linked / no grades yet).
    success = 0
    for cid in course_ids:
        try:
            logger.info(f"Posting Gradescope grades for course {cid}...")
            client = GradescopeClient()
            results = client.post_all_grades(cid)
            counts: dict[str, int] = {}
            for result in results:
                status = result.get("status", "unknown")
                counts[status] = counts.get(status, 0) + 1
                if status != "posted":
                    logger.warning(f"  {result.get('title')}: {status} ({result.get('detail', '')})".rstrip())
            logger.success(f"Course {cid} summary: {counts or 'no assignments found'}")
            success += 1
        except Exception as e:
            logger.error(f"Failed to post grades for course {cid}: {e}")

    if success == 0:
        raise typer.Exit(code=1)


DEFAULT_ENGAGEMENT_STAMP = (
    "<p><em>Last updated {updated:%a %b %-d, %Y, %-I:%M %p}. "
    "This score is recalculated weekly from the data available then; it is not live.</em></p>"
)
POINTS_GRADE_SUFFIX = " Points Grade"


def _newest_engagement_csv(output_template: str) -> Path:
    """The newest engagement CSV matching the configured ``output_path`` (``{date}`` → any)."""
    pattern = output_template.replace("{date}", "*")
    base = Path(pattern) if Path(pattern).is_absolute() else PROCESSED_DATA_DIR / pattern
    matches = sorted(base.parent.parent.glob(f"{base.parent.name}/{base.name}"))
    if not matches:
        raise FileNotFoundError(f"No engagement CSV matches {base}")
    return matches[-1]


def _engagement_grade_items(csv_path: Path) -> list[str]:
    """Grade item names from a Brightspace import CSV's ``<item> Points Grade`` columns."""
    columns = pd.read_csv(csv_path, nrows=0).columns
    return [c.removesuffix(POINTS_GRADE_SUFFIX) for c in columns if c.endswith(POINTS_GRADE_SUFFIX)]


@app.command("upload-engagement")
def upload_engagement(
    csv_path: Annotated[
        Optional[Path],
        typer.Option("--csv", help="Engagement CSV to upload (default: newest processed one)"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(help="Preview the import and the new descriptions without saving"),
    ] = False,
    headless: Annotated[
        bool,
        typer.Option("--headless/--headed", help="Run browser headless or headed (debugging)"),
    ] = True,
):
    """Import engagement scores into Brightspace and stamp their descriptions.

    Uses ``[tool.coursedata.engagement.upload]``: ``course`` (Brightspace ou),
    optional ``stamp`` (HTML; ``{updated}`` is the time the scores were computed
    for), ``marker`` (text that starts the stamp, default "Last updated") and
    ``max_age_hours`` (default 24; older scores are not uploaded). Descriptions
    are only stamped after the grades are imported.
    """
    if not BRIGHTSPACE_AVAILABLE:
        logger.error("edubag Brightspace module is not available.")
        raise typer.Exit(code=1)
    upload_cfg = ENGAGEMENT_CONFIG.get("upload", {})
    course = upload_cfg.get("course")
    if not course:
        logger.error("Set course in [tool.coursedata.engagement.upload] in pyproject.toml.")
        raise typer.Exit(code=1)

    if csv_path is None:
        csv_path = _newest_engagement_csv(
            ENGAGEMENT_CONFIG.get("output_path", "brightspace/grades/{date}/engagement.csv")
        )
    metadata_path = csv_path.with_suffix(".json")
    if not metadata_path.exists():
        logger.error(f"{metadata_path} not found; rerun `python -m coursedata.dataset process engagement`.")
        raise typer.Exit(code=1)
    metadata = json.loads(metadata_path.read_text())
    updated = datetime.fromisoformat(metadata.get("data_pulled_at") or metadata["as_of"])
    computed = datetime.fromisoformat(metadata["computed_at"])
    max_age = timedelta(hours=float(upload_cfg.get("max_age_hours", 24)))
    if datetime.now().astimezone() - computed > max_age:
        logger.error(f"{csv_path} was computed {computed:%Y-%m-%d %H:%M}, over {max_age} ago; not uploading.")
        raise typer.Exit(code=1)

    names = _engagement_grade_items(csv_path)
    marker = upload_cfg.get("marker", "Last updated")
    stamp = upload_cfg.get("stamp", DEFAULT_ENGAGEMENT_STAMP).format(updated=updated)
    logger.info(f"Uploading {csv_path} ({len(names)} grade items) to Brightspace course {course}")

    client = BrightspaceClient()
    try:
        result = client.import_grades(course, csv_path, headless=headless, dry_run=dry_run)
    except LookupError as e:
        logger.error(f"Import failed: {e}")
        raise typer.Exit(code=1) from e
    logger.success(f"Import {result['status']}: {result['students']} students; changed {result['changed']}")

    results = client.stamp_grade_item_descriptions(
        course, names, stamp, marker=marker, headless=headless, dry_run=dry_run
    )
    for name, r in results.items():
        logger.info(f"  {r['status']:>9}  {name}" + (f" ({r['error']})" if "error" in r else ""))
    if any(r["status"] == "failed" for r in results.values()):
        raise typer.Exit(code=1)
    if dry_run:
        logger.info(f"Dry run: nothing saved. Stamp would be: {stamp}")
    else:
        logger.success(f"Descriptions stamped: {stamp}")


_POLL_TITLE_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})\b")


def _should_sync_poll(assignment, today: date, resync_days: int) -> bool:
    """Whether a Poll Everywhere assignment needs its grades synced to the LMS.

    Each sync queues a passback that Poll Everywhere runs in the background, so
    re-syncing old polls delays the new ones. The poll's date is the leading
    YYYY-MM-DD in its name. Sync a poll dated within ``resync_days`` of
    ``today``, or an older one with no sync after its date. Skip polls not yet
    run (dated after today). Sync undated assignments, to be safe.
    """
    m = _POLL_TITLE_DATE.match(assignment.name)
    if not m:
        return True
    try:
        poll_date = date.fromisoformat(m.group(1))
    except ValueError:
        return True
    if poll_date > today:
        return False
    if (today - poll_date).days <= resync_days:
        return True
    last = assignment.last_grade_sync
    return last is None or last.date() <= poll_date


@app.command("sync-polleverywhere-assignments")
def sync_polleverywhere_assignments(
    courses: Annotated[
        Optional[list[str]],
        typer.Option(
            help="Overrides the class IDs from pyproject.toml; if omitted, uses tool.coursedata.polleverywhere.courses",
        ),
    ] = None,
    all_assignments: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Sync every eligible assignment, including old ones already synced and ones not yet run",
        ),
    ] = False,
):
    """Sync Poll Everywhere assignments that need it to the LMS for configured courses.

    By default only polls dated within the last ``resync_days`` days
    ([tool.coursedata.polleverywhere.sync], default 7), and older polls never
    synced since their date, are synced; ``--all`` syncs everything.
    Reads class IDs from [tool.coursedata.polleverywhere] in pyproject.toml unless overridden.
    Requires prior authentication via `edubag polleverywhere authenticate`.
    """
    if not POLLEVERYWHERE_AVAILABLE:
        logger.error("edubag Poll Everywhere module is not available.")
        raise typer.Exit(code=1)

    course_ids = courses or POLLEVERYWHERE_CONFIG.get("courses", [])
    if not course_ids:
        logger.error(
            "No Poll Everywhere courses configured. Set tool.coursedata.polleverywhere.courses in pyproject.toml or pass --courses."
        )
        raise typer.Exit(code=1)

    resync_days = int((POLLEVERYWHERE_CONFIG.get("sync") or {}).get("resync_days", 7))
    today = date.today()
    select = None if all_assignments else (lambda a: _should_sync_poll(a, today, resync_days))

    success = 0
    for cid in course_ids:
        try:
            logger.info(f"Syncing Poll Everywhere assignments for class {cid}...")
            client = PollEverywhereClient()
            cls = client.fetch_class(int(cid), headless=True)
            synced = client.sync_all_assignments_to_lms(cls, headless=True, select=select)
            logger.success(f"Synced {len(synced)} assignment(s) for class {cls.id} ({cls.name}).")
            for assignment in synced:
                logger.info(f"  - {assignment.id}: {assignment.name}")
            success += 1
        except Exception as e:
            logger.error(f"Failed to sync Poll Everywhere assignments for class {cid}: {e}")

    if success == 0:
        raise typer.Exit(code=1)


@app.command("sync-webassign-scores")
def sync_webassign_scores(
    courses: Annotated[
        Optional[list[str]],
        typer.Option(
            help="Overrides the section IDs from pyproject.toml; if omitted, uses tool.coursedata.webassign.courses",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Find 'Send Scores To LMS' but do not click it")
    ] = False,
):
    """Send each configured WebAssign section's scores to the linked LMS.

    WebAssign allows one sync per section per hour, and a sync can overwrite
    score edits made in the LMS gradebook. Reads section IDs from
    [tool.coursedata.webassign] in pyproject.toml unless overridden.
    """
    if not WEBASSIGN_AVAILABLE:
        logger.error("edubag WebAssign module is not available.")
        raise typer.Exit(code=1)

    section_ids = courses or [str(s) for s in WEBASSIGN_CONFIG.get("courses", [])]
    if not section_ids:
        logger.error(
            "No WebAssign sections configured. Set tool.coursedata.webassign.courses in pyproject.toml or pass --courses."
        )
        raise typer.Exit(code=1)

    success = 0
    client = WebAssignClient()
    for section in section_ids:
        try:
            result = client.sync_scores(section, dry_run=dry_run, headless=True)
        except Exception as e:
            logger.error(f"Failed to sync WebAssign scores for section {section}: {e}")
            continue
        if result["dry_run"]:
            logger.info(f"Dry run: {result['message']} for section {section}; nothing sent.")
            success += 1
        elif result["sent"]:
            logger.success(f"{result['message']} (section {section}).")
            success += 1
        else:
            logger.error(f"{result['message']} (section {section}, HTTP {result.get('status')}).")

    if success == 0:
        raise typer.Exit(code=1)


@app.command("sync-gradescope-sections")
def sync_gradescope_sections(
    gradescope_courses: Annotated[
        Optional[list[str]],
        typer.Option(
            "--gradescope-course",
            help="Gradescope course ID or URL (repeatable)",
        ),
    ] = None,
    brightspace_courses: Annotated[
        Optional[list[str]],
        typer.Option(
            "--brightspace-course",
            help="Brightspace course ID or URL (repeatable)",
        ),
    ] = None,
    load_details: Annotated[
        Optional[Path],
        typer.Option(
            "--load-details",
            help="Path to a class details JSON file",
        ),
    ] = None,
    fetch_details: Annotated[
        Optional[bool],
        typer.Option(
            "--fetch-details/--no-fetch-details",
            help="Fetch class details from Gradescope",
        ),
    ] = None,
    exclude: Annotated[
        Optional[list[str]],
        typer.Option(
            "--exclude",
            help="Gradescope course IDs to exclude from class details",
        ),
    ] = None,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--headed",
            help="Run browser headless (for automation) or headed (for debugging)",
        ),
    ] = True,
):
    """Sync Gradescope rosters with Brightspace sections and upload."""
    if not EDUBAG_AVAILABLE or not GRADESCOPE_SECTIONS_AVAILABLE:
        logger.error("edubag Gradescope modules are not available. Cannot sync sections.")
        raise typer.Exit(code=1)

    if not BRIGHTSPACE_AVAILABLE:
        logger.error("edubag Brightspace client is not available. Cannot sync sections.")
        raise typer.Exit(code=1)

    gradescope_courses = [
        _normalize_course_id(c) for c in (gradescope_courses or []) if c
    ]
    brightspace_courses = [
        _normalize_course_id(c) for c in (brightspace_courses or []) if c
    ]
    exclude_ids = set(_normalize_course_id(c) for c in (exclude or []) if c)

    if fetch_details is None and not gradescope_courses and not load_details:
        fetch_details = True

    if gradescope_courses or brightspace_courses:
        if not gradescope_courses or not brightspace_courses:
            logger.error(
                "Both --gradescope-course and --brightspace-course must be provided when specifying courses explicitly."
            )
            raise typer.Exit(code=1)
        if len(gradescope_courses) != len(brightspace_courses):
            logger.error("Gradescope and Brightspace course lists must be the same length.")
            raise typer.Exit(code=1)
        course_pairs = list(zip(gradescope_courses, brightspace_courses))
    else:
        details_path = load_details
        if fetch_details:
            details_path = RAW_DATA_DIR / "gradescope" / "class_details" / "class_details.json"
            details_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(
                f"Fetching Gradescope class details to '{details_path}'"
            )
            username = os.getenv("GRADESCOPE_USERNAME")
            password = None
            if username:
                password = _get_password("gradescope.com", username)

            # Visit configured courses by ID (robust to renames on Gradescope);
            # fall back to matching course_name on the dashboard. Either way,
            # pairing comes from each course's LTI link (lms_course_id) below.
            configured_ids = [
                _normalize_course_id(str(c)) for c in GRADESCOPE_CONFIG.get("courses", []) if c
            ]
            client = GradescopeClient()
            if configured_ids:
                _call_with_headless(
                    client.fetch_class_details,
                    course_ids=configured_ids,
                    output=details_path,
                    username=username,
                    password=password,
                    headless=headless,
                )
            else:
                _call_with_headless(
                    client.fetch_class_details,
                    COURSE_NAME,
                    TERM_NAME,
                    output=details_path,
                    username=username,
                    password=password,
                    headless=headless,
                )
        if details_path is None:
            logger.error("No course IDs specified and no class details source provided.")
            raise typer.Exit(code=1)
        if not details_path.exists():
            logger.error(f"Class details file not found: {details_path}")
            raise typer.Exit(code=1)

        with open(details_path, "r", encoding="utf-8") as f:
            details = json.load(f)

        course_pairs = []
        for entry in details:
            gs_course = entry.get("course_id")
            bs_course = entry.get("lms_course_id")
            if not gs_course or not bs_course:
                continue
            gs_course = _normalize_course_id(str(gs_course))
            bs_course = _normalize_course_id(str(bs_course))
            if gs_course in exclude_ids:
                continue
            course_pairs.append((gs_course, bs_course))

    if not course_pairs:
        logger.error("No course pairs found to sync.")
        raise typer.Exit(code=1)

    raw_rosters_dir = RAW_DATA_DIR / "gradescope" / "rosters" / TODAY
    raw_gradebooks_dir = RAW_DATA_DIR / "brightspace" / "gradebooks" / TODAY
    processed_dir = PROCESSED_DATA_DIR / "gradescope" / "rosters-with-sections" / TODAY
    raw_rosters_dir.mkdir(parents=True, exist_ok=True)
    raw_gradebooks_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    gs_username = os.getenv("GRADESCOPE_USERNAME")
    gs_password = None
    if gs_username:
        gs_password = _get_password("gradescope.com", gs_username)

    bs_username = os.getenv("SSO_USERNAME")
    bs_password = None
    if bs_username:
        bs_password = _get_password("nyu-sso", bs_username)

    gradescope_client = GradescopeClient()
    brightspace_client = BrightspaceClient()

    try:
        _call_with_headless(
            gradescope_client.authenticate,
            username=gs_username,
            password=gs_password,
            headless=headless,
        )
    except Exception as e:
        logger.error(f"Gradescope authentication failed: {e}")
        raise typer.Exit(code=1)

    try:
        _call_with_headless(
            brightspace_client.authenticate,
            username=bs_username,
            password=bs_password,
            headless=headless,
        )
    except Exception as e:
        logger.error(f"Brightspace authentication failed: {e}")
        raise typer.Exit(code=1)

    for gs_course, bs_course in course_pairs:
        logger.info(
            f"Syncing sections for Gradescope {gs_course} with Brightspace {bs_course}..."
        )
        roster_paths = _call_with_headless(
            gradescope_client.save_roster,
            gs_course,
            save_dir=raw_rosters_dir,
            headless=headless,
        )
        if isinstance(roster_paths, list):
            if len(roster_paths) != 1:
                logger.error(
                    f"Expected 1 roster file for course {gs_course}, got {len(roster_paths)}."
                )
                raise typer.Exit(code=1)
            roster_path = Path(roster_paths[0])
        else:
            roster_path = Path(roster_paths)

        gradebook_paths = None
        last_error: Exception | None = None
        for attempt_headless in (headless, False):
            try:
                gradebook_paths = _call_with_headless(
                    brightspace_client.save_gradebook,
                    bs_course,
                    save_dir=raw_gradebooks_dir,
                    headless=attempt_headless,
                )
                break
            except Exception as e:
                last_error = e
                mode = "headless" if attempt_headless else "headed"
                logger.warning(
                    f"Brightspace gradebook download failed in {mode} mode; retrying. Error: {e}"
                )
                time.sleep(2)

        if gradebook_paths is None:
            fallback = _find_fallback_gradebook(roster_path)
            if fallback:
                logger.warning(
                    f"Using most recent gradebook matching this course's roster: {fallback}"
                )
                gradebook_paths = [fallback]
            else:
                logger.error(
                    f"No saved Brightspace gradebook matches the roster for course {bs_course}."
                )
                raise typer.Exit(code=1) from last_error
        if isinstance(gradebook_paths, list):
            if len(gradebook_paths) != 1:
                logger.error(
                    f"Expected 1 gradebook file for course {bs_course}, got {len(gradebook_paths)}."
                )
                raise typer.Exit(code=1)
            gradebook_path = Path(gradebook_paths[0])
        else:
            gradebook_path = Path(gradebook_paths)

        output_path = processed_dir / roster_path.name
        roster_with_sections = _add_sections_to_roster(
            roster_path, gradebook_path, output_path
        )
        if roster_with_sections is None:
            roster_with_sections = output_path
        else:
            roster_with_sections = Path(roster_with_sections)
            if roster_with_sections.resolve() != output_path.resolve():
                try:
                    shutil.copy2(roster_with_sections, output_path)
                    roster_with_sections = output_path
                except Exception as e:
                    logger.error(
                        "Failed to copy roster-with-sections to processed directory: "
                        f"{output_path}. Error: {e}"
                    )
                    raise typer.Exit(code=1)

        _call_with_headless(
            gradescope_client.send_roster,
            gs_course,
            roster_with_sections,
            headless=headless,
        )
        logger.success(
            f"Roster with sections uploaded for Gradescope course {gs_course}."
        )


@app.command()
def daily():
    """Run configured local tasks for the day.

    Configure step order in ``[tool.coursedata.daily].tasks`` in ``pyproject.toml``.
    """
    step_handlers = {
        "sync-gradescope-rosters": sync_gradescope_rosters,
        "sync-gradescope-sections": sync_gradescope_sections,
        "post-gradescope-grades": post_gradescope_grades,
        "sync-polleverywhere-assignments": sync_polleverywhere_assignments,
        "sync-webassign-scores": sync_webassign_scores,
    }
    default_steps = ["sync-gradescope-rosters"]

    configured_steps = DAILY_CONFIG.get("tasks")
    if configured_steps is None:
        steps = default_steps
    elif not isinstance(configured_steps, list) or not all(
        isinstance(step, str) for step in configured_steps
    ):
        logger.error(
            "Invalid [tool.coursedata.daily].tasks config. Expected a list of step names."
        )
        raise typer.Exit(code=1)
    else:
        steps = [step.strip() for step in configured_steps if step.strip()]

    unknown_steps = [step for step in steps if step not in step_handlers]
    if unknown_steps:
        logger.error(f"Unknown tasks daily steps: {unknown_steps}")
        logger.error(f"Allowed steps: {sorted(step_handlers)}")
        raise typer.Exit(code=1)

    logger.info("Running tasks daily pipeline")
    for step in steps:
        logger.info(f"  -> {step}")
        step_handlers[step]()

    logger.success("Tasks daily pipeline complete.")


if __name__ == "__main__":
    app()
