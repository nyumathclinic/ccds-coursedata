"""Course dataset CLI.

Command groups:
  get      Fetch raw data from external sources into RAW_DATA_DIR.
  process  Process raw/interim data into PROCESSED_DATA_DIR.
  report   Generate reports and save to REPORTS_DIR.

Use ``dataset <group> --help`` for details on each group.
"""

from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

from loguru import logger
from rich.progress import Progress, SpinnerColumn, TextColumn
import typer
from coursedata.config import DAILY_CONFIG

from . import aim as _aim
from . import albert as _albert
from . import artifacts as _artifacts
from . import brightspace as _brightspace
from . import calendars as _calendars
from . import drive as _drive
from . import edstem as _edstem
from . import engagement as _engagement
from . import enrollment as _enrollment
from . import gmail as _gmail
from . import gradescope as _gradescope
from . import photo_rosters as _photo_rosters
from . import polleverywhere as _polleverywhere
from . import sections as _sections
from . import webassign as _webassign

try:
    from . import progress as _progress

    _PROGRESS_AVAILABLE = True
except ImportError as exc:
    _PROGRESS_AVAILABLE = False
    _PROGRESS_IMPORT_ERROR = exc

app = typer.Typer(
    help="Course data management CLI.",
    no_args_is_help=True,
)

# ---------------------------------------------------------------------------
# get group
# ---------------------------------------------------------------------------

get_app = typer.Typer(
    help="Fetch raw data from external sources into RAW_DATA_DIR.",
    no_args_is_help=False,
)


@get_app.callback(invoke_without_command=True)
def get_callback(
    ctx: typer.Context,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--headed",
            help="Run browser headless (for automation) or headed (for debugging).",
        ),
    ] = True,
) -> None:
    """Fetch raw data from all sources. Run without a subcommand to fetch everything."""
    ctx.ensure_object(dict)
    ctx.obj["headless"] = headless
    if ctx.invoked_subcommand is None:
        sources = [
            ("albert", _albert.run_all),
            ("brightspace", _brightspace.run_all),
            ("drive", _drive.run_all),
            ("gradescope", _gradescope.run_all),
            ("edstem", _edstem.run_all),
            ("webassign", _webassign.run_all),
            ("polleverywhere", _polleverywhere.run_all),
        ]
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            for name, run_fn in sources:
                task = progress.add_task(f"Fetching {name} data…", total=None)
                run_fn(headless=headless)
                progress.remove_task(task)


get_app.add_typer(_albert.app, name="albert")
get_app.add_typer(_brightspace.app, name="brightspace")
get_app.add_typer(_drive.app, name="drive")
get_app.add_typer(_gradescope.app, name="gradescope")
get_app.add_typer(_edstem.app, name="edstem")
get_app.add_typer(_webassign.app, name="webassign")
get_app.add_typer(_polleverywhere.app, name="polleverywhere")
get_app.command("aim")(_aim.aim_cmd)  # per exam / scheduled, so not in the bare `get`

app.add_typer(get_app, name="get")

# ---------------------------------------------------------------------------
# process group
# ---------------------------------------------------------------------------

process_app = typer.Typer(
    help="Process raw/interim data into PROCESSED_DATA_DIR.",
    no_args_is_help=False,
)


@process_app.callback(invoke_without_command=True)
def process_callback(ctx: typer.Context) -> None:
    """Process all data. Run without a subcommand to run everything."""
    if ctx.invoked_subcommand is None:
        commands = [
            ("enrollment rosters", _enrollment.process_all),
            ("gmail filters", _gmail.process_all),
        ]
        commands.append(("engagement scores", _engagement.process_all))
        if _PROGRESS_AVAILABLE:
            commands.append(("midterm progress report", _progress.process_all))
        else:
            logger.warning(
                f"Skipping midterm progress command because dependencies are missing: {_PROGRESS_IMPORT_ERROR}"
            )
        commands.append(("sections dashboard dataset", _sections.process_all))
        commands.append(("section calendars", _calendars.process_all))
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            for name, run_fn in commands:
                task = progress.add_task(f"Processing {name}…", total=None)
                run_fn()
                progress.remove_task(task)


@process_app.command("enrollment")
def process_enrollment(
    rosters_dir: Annotated[
        Optional[Path],
        typer.Option(help="Directory containing dated roster subdirectories"),
    ] = None,
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for enrollment rosters")
    ] = None,
) -> None:
    """Generate enrollment rosters for all sections."""
    _enrollment._rosters_impl(rosters_dir=rosters_dir, output_dir=output_dir)


@process_app.command("gmail-filters")
def process_gmail_filters(
    roster_paths: Annotated[
        Optional[list[Path]],
        typer.Option(
            help="One or more Albert roster XLS files. If not set, the most recently downloaded rosters will be used."
        ),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option(
            help="Path to save the Gmail filter XML file. If not set, save to processed data directory."
        ),
    ] = None,
) -> None:
    """Generate Gmail filters XML from Albert roster XLS files."""
    _gmail._filters_impl(roster_paths=roster_paths, output=output)


app.add_typer(process_app, name="process")


@process_app.command("engagement")
def process_engagement_cmd(
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output CSV path (overrides configured output_path)."),
    ] = None,
    keep_source_columns: Annotated[
        Optional[bool],
        typer.Option(
            "--keep-source-cols/--no-source-cols", help="Include per-source columns in output."
        ),
    ] = None,
    report: Annotated[
        bool,
        typer.Option("--report/--no-report", help="Print and save a validation report."),
    ] = True,
    report_dir: Annotated[
        Optional[Path],
        typer.Option(help="Directory for report files (overrides configured report_path)."),
    ] = None,
    as_of: Annotated[
        Optional[datetime],
        typer.Option(
            "--as-of",
            formats=["%Y-%m-%d", "%Y-%m-%dT%H:%M"],
            help="Count only gradebook items due by this local date/time (default: now).",
        ),
    ] = None,
) -> None:
    """Compute engagement scores and save to PROCESSED_DATA_DIR."""
    _engagement._process_impl(
        output_path=output,
        keep_source_columns=keep_source_columns,
        with_report=report,
        report_dir=report_dir,
        as_of=as_of,
    )


@process_app.command("midterm-progress")
def process_midterm_progress_cmd(
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output CSV path override."),
    ] = None,
) -> None:
    """Generate a syllabus-aligned midterm progress report CSV."""
    if not _PROGRESS_AVAILABLE:
        logger.error(
            f"midterm-progress command is unavailable because dependencies are missing: {_PROGRESS_IMPORT_ERROR}"
        )
        raise typer.Exit(code=1)
    _progress._build_midterm_progress_report(output_path=output)


@process_app.command("sections")
def process_sections_cmd(
    input_path: Annotated[
        Optional[Path],
        typer.Option("--input", help="Path to class_details JSON file or directory"),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", help="Output directory for canonical sections files"),
    ] = None,
) -> None:
    """Build canonical sections CSV/JSON from Albert class details."""
    _sections._process_impl(input_path=input_path, output_dir=output_dir)


@process_app.command("photo-rosters")
def process_photo_rosters_cmd() -> None:
    """Convert the latest Albert photo rosters to JSON and Anki decks."""
    _photo_rosters.process_all()


@process_app.command("artifacts")
def process_artifacts_cmd(
    exam_dirs: Annotated[
        Optional[list[Path]],
        typer.Argument(
            help="Exam directories of scanned PDFs, or exam names under RAW_DATA_DIR/artifacts (default: all of them)"
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="List new files, exams, and missing templates; write nothing."),
    ] = False,
    forget: Annotated[
        Optional[str],
        typer.Option(
            help="Delete this batch folder and its ledger rows, so its files are processed again."
        ),
    ] = None,
) -> None:
    """Reorganize new scanned exams into a batch of per-version PDFs and bubblesheets for Gradescope."""
    _artifacts.process_all(exam_dirs, dry_run=dry_run, forget=forget)


@process_app.command("webassign")
def process_webassign_cmd(
    date: Annotated[
        Optional[str],
        typer.Option(help="Download date to process, YYYY-MM-DD (default: the newest)"),
    ] = None,
) -> None:
    """Convert WebAssign roster and scores downloads to plain CSV and JSON."""
    _webassign._process_impl(date=date)


@process_app.command("calendars")
def process_calendars_cmd(
    sections_path: Annotated[
        Optional[Path],
        typer.Option("--sections-path", help="Path to canonical sections JSON file"),
    ] = None,
    calendar_csv: Annotated[
        Optional[Path],
        typer.Option("--calendar-csv", help="Path to the raw course calendar CSV file"),
    ] = None,
    class_details_path: Annotated[
        Optional[Path],
        typer.Option(
            "--class-details-path",
            help="Path to raw Albert class_details JSON file or directory (used for course code in filenames)",
        ),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", help="Output directory for per-section .ics files"),
    ] = None,
) -> None:
    """Build per-section .ics calendar files from sections and the course calendar CSV."""
    _calendars._process_impl(
        sections_path=sections_path,
        calendar_csv_path=calendar_csv,
        class_details_path=class_details_path,
        output_dir=output_dir,
    )


@process_app.command("gradescope-grading")
def process_gradescope_grading_cmd(
    exam: Annotated[
        Optional[str],
        typer.Argument(help="Exam key in [tool.coursedata.gradescope.grading] (optional if only one)"),
    ] = None,
    snapshot: Annotated[
        Optional[Path],
        typer.Option(help="Snapshot directory to process (default: the newest)"),
    ] = None,
) -> None:
    """Build grading progress, score statistics, and missing-part lists for a Gradescope exam."""
    from .gradescope import grading as _grading

    _grading._process_impl(exam, snapshot_dir=snapshot)


@process_app.command("gradescope-brightspace")
def process_gradescope_brightspace_cmd(
    exam: Annotated[
        Optional[str],
        typer.Argument(help="Exam key in [tool.coursedata.gradescope.grading] (optional if only one)"),
    ] = None,
    fetch: Annotated[
        bool,
        typer.Option("--fetch/--no-fetch", help="Take a fresh Gradescope snapshot first (default) or use the newest"),
    ] = True,
) -> None:
    """Write Brightspace grade-import CSVs of an exam's scores, one per Brightspace site."""
    from .gradescope import brightspace_export

    brightspace_export.run(exam, fetch=fetch)


# ---------------------------------------------------------------------------
# report group
# ---------------------------------------------------------------------------

report_app = typer.Typer(
    help="Generate reports and save to REPORTS_DIR.",
    no_args_is_help=False,
)


@report_app.callback(invoke_without_command=True)
def report_callback(ctx: typer.Context) -> None:
    """Generate all reports. Run without a subcommand to run everything."""
    if ctx.invoked_subcommand is None:
        commands = [
            ("enrollment reports", _enrollment.report_all),
        ]
        commands.append(("engagement report", _engagement.report_all))
        commands.append(("sections dashboard report", _sections.report_all))
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            for name, run_fn in commands:
                task = progress.add_task(f"Generating {name}…", total=None)
                run_fn()
                progress.remove_task(task)


@report_app.command("enrollment")
def report_enrollment(
    rosters_dir: Annotated[
        Optional[Path],
        typer.Option(help="Directory containing dated roster subdirectories"),
    ] = None,
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for enrollment reports")
    ] = None,
) -> None:
    """Generate enrollment reports for all sections."""
    _enrollment._reports_impl(rosters_dir=rosters_dir, output_dir=output_dir)


app.add_typer(report_app, name="report")


@report_app.command("engagement")
def report_engagement_cmd(
    report_dir: Annotated[
        Optional[Path],
        typer.Option(help="Directory for report files (overrides configured report_path)."),
    ] = None,
    as_of: Annotated[
        Optional[datetime],
        typer.Option(
            "--as-of",
            formats=["%Y-%m-%d", "%Y-%m-%dT%H:%M"],
            help="Count only gradebook items due by this local date/time (default: now).",
        ),
    ] = None,
) -> None:
    """Re-compute engagement and emit a validation report without saving a CSV."""
    _engagement._report_impl(report_dir=report_dir, as_of=as_of)


@report_app.command("sections")
def report_sections_cmd(
    processed_json: Annotated[
        Optional[Path],
        typer.Option("--processed-json", help="Path to canonical sections JSON file"),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", help="Output directory for sections report artifacts"),
    ] = None,
) -> None:
    """Generate sections dashboard HTML and summary report."""
    _sections._reports_impl(processed_json_path=processed_json, output_dir=output_dir)


@report_app.command("gradescope-grading")
def report_gradescope_grading_cmd(
    exam: Annotated[
        Optional[str],
        typer.Argument(help="Exam key in [tool.coursedata.gradescope.grading] (optional if only one)"),
    ] = None,
    refresh: Annotated[
        int, typer.Option(help="Seconds between automatic page reloads")
    ] = 60,
) -> None:
    """Render the grading dashboard HTML (kept under data/, since it lists students)."""
    from .gradescope import grading as _grading

    path = _grading._report_impl(exam, refresh_seconds=refresh)
    typer.echo(path.resolve().as_uri())


# ---------------------------------------------------------------------------
# watch group
# ---------------------------------------------------------------------------

watch_app = typer.Typer(
    help="Fetch, process and report in a loop, for live dashboards.",
    no_args_is_help=True,
)


@watch_app.command("gradescope-grading")
def watch_gradescope_grading_cmd(
    exam: Annotated[
        Optional[str],
        typer.Argument(help="Exam key in [tool.coursedata.gradescope.grading] (optional if only one)"),
    ] = None,
    every: Annotated[
        str, typer.Option(help="Time between refreshes, e.g. 90s, 3m, 1h")
    ] = "3m",
    keep: Annotated[
        int, typer.Option(help="Raw snapshots to keep (0 keeps all); history.csv keeps progress")
    ] = 20,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the dashboard in a browser")
    ] = True,
    publish: Annotated[
        Optional[bool],
        typer.Option(
            "--publish/--no-publish",
            help="Upload the public page after each refresh (default: if publishing is configured)",
        ),
    ] = None,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--headed",
            help="Run browser headless (for automation) or headed (for debugging).",
        ),
    ] = True,
) -> None:
    """Refresh a Gradescope exam's grading dashboard until interrupted (Ctrl-C)."""
    from .gradescope import grading as _grading

    _grading._watch_impl(
        exam,
        every=_grading.parse_duration(every),
        headless=headless,
        keep=keep,
        open_browser=open_browser,
        publish=publish,
    )


app.add_typer(watch_app, name="watch")


# ---------------------------------------------------------------------------
# publish group
# ---------------------------------------------------------------------------

publish_app = typer.Typer(
    help="Upload reports to a web host.",
    no_args_is_help=True,
)


@publish_app.command("gradescope-grading")
def publish_gradescope_grading_cmd(
    exam: Annotated[
        Optional[str],
        typer.Argument(help="Exam key in [tool.coursedata.gradescope.grading] (optional if only one)"),
    ] = None,
) -> None:
    """Upload the public grading dashboard (no student identifiers), restricted to its viewers' NetIDs."""
    from .gradescope import grading as _grading

    target = _grading.load_publish()
    if target is None:
        logger.error("Publishing is not configured: add [tool.coursedata.gradescope.grading.publish]")
        raise typer.Exit(code=1)
    _grading.ensure_connection(target)
    typer.echo(_grading.publish_dashboard(exam))


app.add_typer(publish_app, name="publish")


# ---------------------------------------------------------------------------
# daily command
# ---------------------------------------------------------------------------


@app.command()
def daily(
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--headed",
            help="Run browser headless (for automation) or headed (for debugging).",
        ),
    ] = True,
) -> None:
    """Run configured daily data processing steps.

    Configure step order in ``[tool.coursedata.daily].dataset`` in ``pyproject.toml``.
    """

    def _process_midterm_progress() -> None:
        if _PROGRESS_AVAILABLE:
            _progress.process_all()
        else:
            logger.warning(
                "Skipping process.midterm-progress because dependencies are missing: "
                f"{_PROGRESS_IMPORT_ERROR}"
            )

    step_handlers = {
        "get.albert": lambda: _albert.run_all(headless=headless),
        "get.albert-photo-rosters": lambda: _albert._photo_rosters_impl(headless=headless),
        "get.brightspace": lambda: _brightspace.run_all(headless=headless),
        "get.brightspace-quizzes": lambda: _brightspace._quizzes_impl(due=True, headless=headless),
        "get.drive": lambda: _drive.run_all(headless=headless),
        "get.gradescope": lambda: _gradescope.run_all(headless=headless),
        "get.edstem": lambda: _edstem.run_all(headless=headless),
        "get.webassign": lambda: _webassign.run_all(headless=headless),
        "get.polleverywhere": lambda: _polleverywhere.run_all(headless=headless),
        "process.enrollment": _enrollment.process_all,
        "process.gmail-filters": _gmail.process_all,
        "process.engagement": _engagement.process_all,
        "process.midterm-progress": _process_midterm_progress,
        "process.photo-rosters": _photo_rosters.process_all,
        "process.webassign": _webassign.process_all,
        "process.sections": _sections.process_all,
        "process.calendars": _calendars.process_all,
        "report.enrollment": _enrollment.report_all,
        "report.engagement": _engagement.report_all,
        "report.sections": _sections.report_all,
    }

    default_steps = [
        "get.albert",
        "get.brightspace",
        "get.drive",
        "get.gradescope",
        "get.edstem",
        "process.enrollment",
        "process.gmail-filters",
        "process.engagement",
        "process.midterm-progress",
        "process.sections",
        "process.calendars",
        "report.enrollment",
        "report.engagement",
        "report.sections",
    ]

    configured_steps = DAILY_CONFIG.get("dataset")
    if configured_steps is None:
        steps = default_steps
    elif not isinstance(configured_steps, list) or not all(
        isinstance(step, str) for step in configured_steps
    ):
        logger.error(
            "Invalid [tool.coursedata.daily].dataset config. Expected a list of step names."
        )
        raise typer.Exit(code=1)
    else:
        steps = [step.strip() for step in configured_steps if step.strip()]

    unknown_steps = [step for step in steps if step not in step_handlers]
    if unknown_steps:
        logger.error(f"Unknown dataset daily steps: {unknown_steps}")
        logger.error(f"Allowed steps: {sorted(step_handlers)}")
        raise typer.Exit(code=1)

    logger.info("Running dataset daily pipeline")
    for step in steps:
        logger.info(f"  -> {step}")
        step_handlers[step]()

    logger.success("Dataset daily pipeline complete.")


# ---------------------------------------------------------------------------
# Backward-compatible deprecated commands
# ---------------------------------------------------------------------------

_DEPRECATION_FMT = (
    "The '{old}' command is deprecated and will be removed in a future version. "
    "Use '{new}' instead."
)


@app.command("brightspace-gradebooks", hidden=True)
def _compat_brightspace_gradebooks(
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for Brightspace gradebooks")
    ] = None,
    clean: Annotated[
        bool,
        typer.Option(help="Remove existing files in output directories before fetching"),
    ] = False,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--headed",
            help="Run browser headless (for automation) or headed (for debugging).",
        ),
    ] = True,
) -> None:
    """[Deprecated] Use 'get brightspace gradebooks' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="brightspace-gradebooks", new="get brightspace gradebooks"),
        err=True,
    )
    _brightspace._gradebooks_impl(output_dir=output_dir, clean=clean, headless=headless)


@app.command("brightspace-attendance", hidden=True)
def _compat_brightspace_attendance(
    output_dir: Annotated[
        Optional[Path],
        typer.Option(help="Output directory for Brightspace attendance files"),
    ] = None,
    clean: Annotated[
        bool,
        typer.Option(help="Remove existing files in output directories before fetching"),
    ] = False,
    headless: Annotated[
        bool,
        typer.Option(
            "--headless/--headed",
            help="Run browser headless (for automation) or headed (for debugging).",
        ),
    ] = True,
) -> None:
    """[Deprecated] Use 'get brightspace attendance' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="brightspace-attendance", new="get brightspace attendance"),
        err=True,
    )
    _brightspace._attendance_impl(output_dir=output_dir, clean=clean, headless=headless)


@app.command("albert-rosters", hidden=True)
def _compat_albert_rosters(
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for the rosters file")
    ] = None,
    convert_to_csv: Annotated[
        bool, typer.Option(help="Convert the fetched Excel files to CSV format")
    ] = True,
    csv_output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for CSV files")
    ] = None,
    clean: Annotated[
        bool,
        typer.Option(help="Remove existing files in output directories before fetching"),
    ] = False,
) -> None:
    """[Deprecated] Use 'get albert rosters' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="albert-rosters", new="get albert rosters"),
        err=True,
    )
    _albert._rosters_impl(
        output_dir=output_dir,
        convert_to_csv=convert_to_csv,
        csv_output_dir=csv_output_dir,
        clean=clean,
    )


@app.command("albert-class-details", hidden=True)
def _compat_albert_class_details(
    output: Annotated[
        Optional[Path], typer.Option(help="Output path for the class details file")
    ] = None,
) -> None:
    """[Deprecated] Use 'get albert class-details' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="albert-class-details", new="get albert class-details"),
        err=True,
    )
    _albert._class_details_impl(output=output)


@app.command("gradescope-class-details", hidden=True)
def _compat_gradescope_class_details(
    output: Annotated[
        Optional[Path], typer.Option(help="Output path for the class details file")
    ] = None,
) -> None:
    """[Deprecated] Use 'get gradescope class-details' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(
            old="gradescope-class-details", new="get gradescope class-details"
        ),
        err=True,
    )
    _gradescope._class_details_impl(output=output)


@app.command("gradescope-rosters", hidden=True)
def _compat_gradescope_rosters(
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for Gradescope rosters")
    ] = None,
    clean: Annotated[
        bool,
        typer.Option(help="Remove existing files in output directories before fetching"),
    ] = False,
) -> None:
    """[Deprecated] Use 'get gradescope rosters' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="gradescope-rosters", new="get gradescope rosters"),
        err=True,
    )
    _gradescope._rosters_impl(output_dir=output_dir, clean=clean)


@app.command("edstem-analytics", hidden=True)
def _compat_edstem_analytics(
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for EdStem analytics")
    ] = None,
    clean: Annotated[
        bool,
        typer.Option(help="Remove existing files in output directories before fetching"),
    ] = False,
) -> None:
    """[Deprecated] Use 'get edstem analytics' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="edstem-analytics", new="get edstem analytics"),
        err=True,
    )
    _edstem._analytics_impl(output_dir=output_dir, clean=clean)


@app.command("enrollment-rosters", hidden=True)
def _compat_enrollment_rosters(
    rosters_dir: Annotated[
        Optional[Path],
        typer.Option(help="Directory containing dated roster subdirectories"),
    ] = None,
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for enrollment rosters")
    ] = None,
) -> None:
    """[Deprecated] Use 'process enrollment' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="enrollment-rosters", new="process enrollment"),
        err=True,
    )
    _enrollment._rosters_impl(rosters_dir=rosters_dir, output_dir=output_dir)


@app.command("enrollment-reports", hidden=True)
def _compat_enrollment_reports(
    rosters_dir: Annotated[
        Optional[Path],
        typer.Option(help="Directory containing dated roster subdirectories"),
    ] = None,
    output_dir: Annotated[
        Optional[Path], typer.Option(help="Output directory for enrollment reports")
    ] = None,
) -> None:
    """[Deprecated] Use 'report enrollment' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="enrollment-reports", new="report enrollment"),
        err=True,
    )
    _enrollment._reports_impl(rosters_dir=rosters_dir, output_dir=output_dir)


@app.command("gmail-filters", hidden=True)
def _compat_gmail_filters(
    roster_paths: Annotated[
        Optional[list[Path]],
        typer.Option(
            help="One or more Albert roster XLS files. If not set, the most recently downloaded rosters will be used."
        ),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option(
            help="Path to save the Gmail filter XML file. If not set, save to processed data directory."
        ),
    ] = None,
) -> None:
    """[Deprecated] Use 'process gmail-filters' instead."""
    typer.echo(
        _DEPRECATION_FMT.format(old="gmail-filters", new="process gmail-filters"),
        err=True,
    )
    _gmail._filters_impl(roster_paths=roster_paths, output=output)
