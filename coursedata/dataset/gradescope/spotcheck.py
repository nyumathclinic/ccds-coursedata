"""Spot checks of rubric adherence while an exam is being graded.

Nothing here grades or judges student work: it counts how graders use the rubric, picks
submissions for the instructor to look at in Gradescope, and keeps the instructor's verdicts.
Enabled per exam by a ``spotcheck`` table (every key optional)::

    [tool.coursedata.gradescope.grading.final.spotcheck]
    parts = ["FR"]                    # parts to check (default: all); their evaluations are fetched
    ignore_graders = ["Gradescope AI"]
    seed = "final"                    # sampling seed (default: the exam key)
    early_n = 10                      # check each grader's first N graded per problem
    rate = 0.05                       # then this share at random (problems with several graders)
    single_rate = 0.10                # ...or this share on problems one grader grades alone
    min_per_grader = 5                # at least this many per grader and problem
    max_flagged = 5                   # at most this many per grader, problem and flag
    min_n = 10                        # graded submissions a grader needs before peer comparison
    z = 2.5                           # |z| that marks a grader as differing from peers

From each version's "Export Evaluations" (rubric items applied per question submission):

* **Flags** per evaluation: a point adjustment, an adjustment without a comment, no rubric
  item applied.
* **Peer comparison** on problems graded by more than one grader: each rubric item's usage
  rate and the mean percent score of a grader against the other graders of that problem
  (two-proportion / two-mean z). Single-grader problems get a larger random sample instead.
* **Samples**, stable from run to run (a hash of the question submission ID and the seed): each
  grader's first graded submissions per problem (first seen in a snapshot), a random share,
  flagged evaluations, and evaluations behind a peer outlier. Once sampled, always sampled.
* **Checklist** ``spot_checks.html``: the samples, with links into Gradescope and OK / Issue
  buttons. Verdicts are kept in the browser and exported as ``<exam>-spot-check-verdicts.csv``
  to ``~/Downloads`` (or the exam's processed directory); the next ``process`` picks them up.

Everything stays under ``data/`` (git-ignored) and is never published. The processed files carry
Gradescope IDs, grader names and rubric usage only: no student names, emails or comment text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import html
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
import pandas as pd

if TYPE_CHECKING:
    from .grading import Exam, Snapshot

DOWNLOADS_DIR = Path("~/Downloads").expanduser()
VERDICTS_FILE = "spot_check_verdicts.csv"
SEEN_FILE = "evaluations_seen.csv"
VERDICT_COLUMNS = [
    "assignment_id",
    "question_submission_id",
    "verdict",
    "note",
    "reviewed_at",
    "score_seen",
]
SAMPLE_COLUMNS = [
    "assignment_id",
    "question_submission_id",
    "course",
    "question_id",
    "part",
    "problem",
    "version",
    "grader",
    "score",
    "max_points",
    "adjustment",
    "has_comment",
    "items",
    "reasons",
    "sampled_at",
]
FLAGS = {"unexplained_adjustment": "adjustment without comment", "no_rubric": "no rubric item"}
OUTLIER_SAMPLES = 3  # evaluations sampled behind each peer outlier


@dataclass
class SpotCheckConfig:
    parts: list[str] | None = None
    ignore_graders: list[str] = field(default_factory=lambda: ["Gradescope AI"])
    seed: str = ""
    early_n: int = 10
    rate: float = 0.05
    single_rate: float = 0.10
    min_per_grader: int = 5
    max_flagged: int = 5
    min_n: int = 10
    z: float = 2.5

    @classmethod
    def from_config(cls, table: dict, exam_key: str) -> SpotCheckConfig:
        known = set(cls.__dataclass_fields__)
        unknown = set(table) - known
        if unknown:
            raise ValueError(
                f"Unknown keys in [tool.coursedata.gradescope.grading.{exam_key}.spotcheck]: {unknown}"
            )
        cfg = cls(**table)
        cfg.seed = str(cfg.seed or exam_key)
        return cfg

    def checks_part(self, part: str) -> bool:
        return self.parts is None or part in self.parts


# ---------------------------------------------------------------------------
# evaluations
# ---------------------------------------------------------------------------


@dataclass
class Evaluations:
    evaluations: (
        pd.DataFrame
    )  # one row per question submission, with part/problem/version/question_id
    rubric: pd.DataFrame  # one row per rubric item per version, with problem
    applied: pd.DataFrame  # one row per rubric item applied


def load_evaluations(exam: Exam, snap: Snapshot, snapshot_dir: Path) -> Evaluations | None:
    """Read the evaluations zips of a snapshot (None if it has none)."""
    from edubag.gradescope.evaluations import Evaluations as Raw
    from edubag.gradescope.evaluations import read_evaluations_export

    cfg = exam.spotcheck
    if cfg is None or "evaluations_zip" not in snap.versions:
        return None
    rows = snap.versions[
        snap.versions["evaluations_zip"].notna() & snap.versions["part"].map(cfg.checks_part)
    ]
    if rows.empty:
        return None
    raws = []
    for _, v in rows.iterrows():
        raw = read_evaluations_export(
            snapshot_dir / v["course"] / v["evaluations_zip"], v["assignment_id"]
        )
        for df in (raw.evaluations, raw.rubric, raw.applied):
            df["part"] = v["part"]
            df["version"] = v["version"]
            df["course"] = v["course"]
        raws.append(raw)
    raw = Raw.concat(raws)
    # concat drops empty frames, and with them these columns when every frame is empty (e.g.
    # applied before any rubric item is applied); keep them so the steps below still work.
    for df in (raw.evaluations, raw.rubric, raw.applied):
        for col in ("part", "version", "course"):
            if col not in df.columns:
                df[col] = pd.Series(dtype=object)

    renumber = {p.name: p.question_map for p in exam.parts}

    def problem(df: pd.DataFrame) -> pd.Series:
        return [
            f"{part}.{renumber.get(part, {}).get(aid, {}).get(n, n)}"
            for part, aid, n in zip(df["part"], df["assignment_id"], df["number"])
        ]

    qid = snap.progress.set_index(["assignment_id", "gs_number"])["question_id"].to_dict()
    ev = raw.evaluations
    ev["problem"] = problem(ev)
    ev["question_id"] = [qid.get((a, n)) for a, n in zip(ev["assignment_id"], ev["number"])]
    raw.rubric["problem"] = problem(raw.rubric)
    raw.applied["problem"] = problem(raw.applied)
    return Evaluations(ev, raw.rubric, raw.applied)


# ---------------------------------------------------------------------------
# flags and peer comparison
# ---------------------------------------------------------------------------


def build_flags(evals: pd.DataFrame, cfg: SpotCheckConfig) -> pd.DataFrame:
    """The graded evaluations (of graders not ignored), with flag columns."""
    ev = evals[evals["graded"].astype(bool) & ~evals["grader"].isin(cfg.ignore_graders)].copy()
    adj = pd.to_numeric(ev["adjustment"], errors="coerce").fillna(0)
    ev["adjusted"] = adj != 0
    ev["unexplained_adjustment"] = ev["adjusted"] & ~ev["has_comment"].astype(bool)
    ev["no_rubric"] = ev["items_applied"] == 0
    ev["percent"] = ev["score"] / ev["max_points"].where(ev["max_points"] > 0) * 100
    return ev


# Funnel-plot tests: a grader against everyone grading the problem (themselves included), so a
# single outlying grader does not make the others look like outliers against "their peers".


def _z_prop(x: int, n: int, x_all: int, n_all: int) -> float | None:
    p = x_all / n_all
    se = math.sqrt(p * (1 - p) / n)
    return None if se == 0 else (x / n - p) / se


def _z_mean(mine: pd.Series, everyone: pd.Series) -> float | None:
    mine, everyone = mine.dropna(), everyone.dropna()
    if len(mine) < 2 or len(everyone) < 3:
        return None
    se = everyone.std() / math.sqrt(len(mine))
    return None if se == 0 or pd.isna(se) else (mine.mean() - everyone.mean()) / se


def shared_problems(flags: pd.DataFrame, cfg: SpotCheckConfig) -> set[str]:
    """Problems with at least two graders who have graded ``min_n`` each."""
    counts = flags.groupby(["problem", "grader"]).size()
    eligible = counts[counts >= cfg.min_n].reset_index()
    return set(eligible.groupby("problem").size().loc[lambda s: s >= 2].index)


def peer_outliers(
    flags: pd.DataFrame, applied: pd.DataFrame, rubric: pd.DataFrame, cfg: SpotCheckConfig
) -> pd.DataFrame:
    """Graders whose rubric-item usage or mean score differs from the problem's on a shared problem.

    Each grader is compared with all the graders of the problem together (``overall``), by z
    score. Rubric items are matched across versions by description; an item is compared only
    among the versions that have it.
    """
    columns = ["problem", "grader", "kind", "item", "grader_rate", "overall", "n", "n_all", "z"]
    rows = []
    desc = rubric.set_index(["assignment_id", "number", "rubric_number"])["description"]
    used = applied.join(desc, on=["assignment_id", "number", "rubric_number"])
    for problem in sorted(shared_problems(flags, cfg)):
        ev = flags[flags["problem"] == problem]
        counts = ev.groupby("grader").size()
        for grader in counts[counts >= cfg.min_n].index:
            mine = ev[ev["grader"] == grader]
            z = _z_mean(mine["percent"], ev["percent"])
            if z is not None and abs(z) >= cfg.z:
                rows.append(
                    [problem, grader, "score", "mean percent", mine["percent"].mean(), ev["percent"].mean(),
                     len(mine), len(ev), z]
                )  # fmt: skip
            items = (
                rubric[rubric["problem"] == problem]
                .groupby("description")["assignment_id"]
                .agg(set)
            )
            for description, versions in items.items():
                m, a = (
                    mine[mine["assignment_id"].isin(versions)],
                    ev[ev["assignment_id"].isin(versions)],
                )
                if len(m) < cfg.min_n or a["grader"].nunique() < 2:
                    continue
                hit = set(
                    used[(used["problem"] == problem) & (used["description"] == description)][
                        "question_submission_id"
                    ]
                )
                x, x_all = (
                    int(m["question_submission_id"].isin(hit).sum()),
                    int(a["question_submission_id"].isin(hit).sum()),
                )
                z = _z_prop(x, len(m), x_all, len(a))
                if z is not None and abs(z) >= cfg.z:
                    rows.append(
                        [
                            problem,
                            grader,
                            "item",
                            description,
                            x / len(m),
                            x_all / len(a),
                            len(m),
                            len(a),
                            z,
                        ]
                    )
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


def _u(seed: str, qsid: str) -> float:
    """A uniform number in [0, 1) fixed by the seed and the question submission ID."""
    digest = hashlib.sha256(f"{seed}:{qsid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def update_seen(flags: pd.DataFrame, seen: pd.DataFrame, fetched_at: datetime) -> pd.DataFrame:
    """When each evaluation was first seen graded (stands in for when it was graded)."""
    seen = (
        seen if not seen.empty else pd.DataFrame(columns=["question_submission_id", "first_seen"])
    )
    new = flags.loc[
        ~flags["question_submission_id"].isin(seen["question_submission_id"]),
        ["question_submission_id"],
    ]
    new = new.assign(first_seen=fetched_at.isoformat(timespec="seconds"))
    return pd.concat([seen, new], ignore_index=True)


def draw_samples(
    flags: pd.DataFrame,
    outliers: pd.DataFrame,
    applied: pd.DataFrame,
    rubric: pd.DataFrame,
    seen: pd.DataFrame,
    cfg: SpotCheckConfig,
    prior: pd.DataFrame | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Evaluations to spot-check, one row each, with the reasons they were picked."""
    now = now or datetime.now().astimezone()
    ev = flags.merge(seen, on="question_submission_id", how="left")
    ev["u"] = [_u(cfg.seed, q) for q in ev["question_submission_id"]]
    shared = shared_problems(flags, cfg)
    reasons: dict[str, list[str]] = {}

    def pick(rows: pd.DataFrame, reason: str) -> None:
        for q in rows["question_submission_id"]:
            if reason not in reasons.setdefault(q, []):
                reasons[q].append(reason)

    for (problem, grader), g in ev.groupby(["problem", "grader"]):
        g = g.sort_values(["first_seen", "u"])
        pick(g.head(cfg.early_n), f"among first {cfg.early_n}")
        rate = cfg.rate if problem in shared else cfg.single_rate
        pick(g[g["u"] < rate], "random")
        for flag, label in FLAGS.items():
            pick(g[g[flag]].sort_values("u").head(cfg.max_flagged), label)
        have = g["question_submission_id"].isin(reasons).sum()
        if have < cfg.min_per_grader:
            rest = g[~g["question_submission_id"].isin(reasons)].sort_values("u")
            pick(rest.head(cfg.min_per_grader - have), "random")

    meta = rubric.set_index(["assignment_id", "number", "rubric_number"])[
        ["description", "position"]
    ]
    used = applied.join(meta, on=["assignment_id", "number", "rubric_number"])
    for _, o in outliers.iterrows():
        g = ev[(ev["problem"] == o["problem"]) & (ev["grader"] == o["grader"])].sort_values("u")
        if o["kind"] == "score":
            g = g.sort_values("percent", ascending=o["z"] < 0)
            label = f"scores {'above' if o['z'] > 0 else 'below'} peers"
        else:
            hit = set(
                used[(used["problem"] == o["problem"]) & (used["description"] == o["item"])][
                    "question_submission_id"
                ]
            )
            g = g[g["question_submission_id"].isin(hit) == (o["z"] > 0)]
            label = f"item used {'more' if o['z'] > 0 else 'less'} often than peers: {_short(o['item'])}"
        pick(g.head(OUTLIER_SAMPLES), label)

    items = (
        used.sort_values(["position"])
        .assign(text=lambda d: d["rubric_number"] + " " + d["description"].fillna(""))
        .groupby("question_submission_id")["text"]
        .agg(list)
    )
    picked = ev[ev["question_submission_id"].isin(reasons)].copy()
    picked["items"] = picked["question_submission_id"].map(lambda q: json.dumps(items.get(q, [])))
    picked["reasons"] = picked["question_submission_id"].map(lambda q: "; ".join(reasons[q]))
    picked["sampled_at"] = now.isoformat(timespec="seconds")
    samples = picked.reindex(columns=SAMPLE_COLUMNS)

    if prior is not None and not prior.empty:
        prior = prior.reindex(columns=SAMPLE_COLUMNS)
        old = prior.set_index("question_submission_id")
        for i, row in samples.iterrows():
            q = row["question_submission_id"]
            if q in old.index:
                samples.at[i, "sampled_at"] = old.at[q, "sampled_at"]
                before = [r for r in str(old.at[q, "reasons"]).split("; ") if r]
                samples.at[i, "reasons"] = "; ".join(
                    dict.fromkeys(before + row["reasons"].split("; "))
                )
        kept = prior[~prior["question_submission_id"].isin(samples["question_submission_id"])]
        samples = pd.concat([samples, kept], ignore_index=True)
    return samples.sort_values(
        ["grader", "problem", "sampled_at", "question_submission_id"]
    ).reset_index(drop=True)


def _short(text: str, n: int = 60) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


# ---------------------------------------------------------------------------
# verdicts
# ---------------------------------------------------------------------------


def verdict_files(
    exam_key: str, processed_dir: Path, downloads: Path = DOWNLOADS_DIR
) -> list[Path]:
    """Verdict files: the merged one in the processed directory and exports from the checklist."""
    pattern = f"{exam_key}-spot-check-verdicts*.csv"
    found = [processed_dir / VERDICTS_FILE, *processed_dir.glob(pattern)]
    if downloads.exists():
        found += downloads.glob(pattern)
    return [p for p in found if p.exists()]


def read_verdicts(paths: list[Path]) -> pd.DataFrame:
    """The latest verdict per question submission across the files."""
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths]
    frames = [f.reindex(columns=VERDICT_COLUMNS).fillna("") for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=VERDICT_COLUMNS)
    all_ = pd.concat(frames, ignore_index=True)
    all_ = all_[all_["question_submission_id"] != ""]
    return (
        all_.sort_values("reviewed_at")
        .drop_duplicates(["assignment_id", "question_submission_id"], keep="last")
        .reset_index(drop=True)
    )


def merge_verdicts(samples: pd.DataFrame, verdicts: pd.DataFrame) -> pd.DataFrame:
    """Samples with ``verdict``/``note``/``reviewed_at`` and ``changed`` (regraded since review)."""
    v = verdicts.reindex(columns=VERDICT_COLUMNS).copy()
    out = samples.drop(
        columns=[c for c in VERDICT_COLUMNS[2:] if c in samples], errors="ignore"
    ).merge(v, on=["assignment_id", "question_submission_id"], how="left")
    for c in ("verdict", "note", "reviewed_at", "score_seen"):
        out[c] = out[c].fillna("")
    seen = pd.to_numeric(out["score_seen"], errors="coerce")
    out["changed"] = (
        (out["verdict"] != "")
        & seen.notna()
        & (seen != pd.to_numeric(out["score"], errors="coerce"))
    )
    return out


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def grader_summary(
    flags: pd.DataFrame, outliers: pd.DataFrame, samples: pd.DataFrame, cfg: SpotCheckConfig
) -> pd.DataFrame:
    """One row per grader and problem: what was flagged, sampled and found."""
    shared = shared_problems(flags, cfg)
    base = (
        flags.groupby(["grader", "problem"])
        .agg(
            graded=("question_submission_id", "size"),
            adjusted=("adjusted", "sum"),
            unexplained_adjustment=("unexplained_adjustment", "sum"),
            no_rubric=("no_rubric", "sum"),
        )
        .reset_index()
    )
    base["shared"] = base["problem"].isin(shared)
    out_text = (
        outliers.assign(
            text=lambda d: [
                ("score" if k == "score" else _short(i, 40)) + f" ({'+' if z > 0 else '−'})"
                for k, i, z in zip(d["kind"], d["item"], d["z"])
            ]
        )
        .groupby(["grader", "problem"])["text"]
        .agg("; ".join)
        if not outliers.empty
        else pd.Series(dtype=str)
    )
    base["outliers"] = [out_text.get((g, p), "") for g, p in zip(base["grader"], base["problem"])]
    s = samples.assign(
        reviewed=samples["verdict"].isin(["ok", "issue"]) & ~samples["changed"],
        issue=samples["verdict"] == "issue",
    )
    agg = (
        s.groupby(["grader", "problem"]).agg(samples=("question_submission_id", "size"), reviewed=("reviewed", "sum"),
                                             issues=("issue", "sum"))
        .reset_index()
    )  # fmt: skip
    base = base.merge(agg, on=["grader", "problem"], how="left")
    for c in ("samples", "reviewed", "issues"):
        base[c] = base[c].fillna(0).astype(int)
    base["status"] = [
        "issues" if i else ("to review" if r < n else ("ok" if n else ""))
        for i, r, n in zip(base["issues"], base["reviewed"], base["samples"])
    ]
    return base.sort_values(["grader", "problem"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# process
# ---------------------------------------------------------------------------


def process(exam: Exam, snap: Snapshot, snapshot_dir: Path, out: Path) -> pd.DataFrame | None:
    """Write flags, samples and the grader summary for an exam with spot checks; return the summary."""
    cfg = exam.spotcheck
    if cfg is None:
        return None
    loaded = load_evaluations(exam, snap, snapshot_dir)
    if loaded is None:
        logger.warning(f"Snapshot {snapshot_dir} has no evaluations; spot checks not updated")
        return None
    flags = build_flags(loaded.evaluations, cfg)
    seen_path = out / SEEN_FILE
    seen = pd.read_csv(seen_path, dtype=str) if seen_path.exists() else pd.DataFrame()
    seen = update_seen(flags, seen, snap.fetched_at)
    outliers = peer_outliers(flags, loaded.applied, loaded.rubric, cfg)
    samples_path = out / "spot_checks.csv"
    prior = pd.read_csv(samples_path, dtype=str) if samples_path.exists() else None
    if prior is not None:
        for c in ("score", "max_points", "adjustment"):
            prior[c] = pd.to_numeric(prior[c], errors="coerce")
        prior["has_comment"] = prior["has_comment"].astype(str) == "True"
    samples = draw_samples(
        flags, outliers, loaded.applied, loaded.rubric, seen, cfg, prior, snap.fetched_at
    )
    verdicts = read_verdicts(verdict_files(exam.key, out))
    samples = merge_verdicts(samples, verdicts)
    summary = grader_summary(flags, outliers, samples, cfg)

    seen.to_csv(seen_path, index=False)
    verdicts.to_csv(out / VERDICTS_FILE, index=False)
    flags.drop(columns=["u"], errors="ignore").to_csv(out / "evaluations.csv", index=False)
    loaded.rubric.to_csv(out / "rubric.csv", index=False)
    outliers.to_csv(out / "outliers.csv", index=False)
    samples.to_csv(samples_path, index=False)
    summary.to_csv(out / "grader_summary.csv", index=False)
    logger.info(
        f"Spot checks: {len(samples)} sampled, {int(samples['verdict'].isin(['ok', 'issue']).sum())} reviewed, "
        f"{int((samples['verdict'] == 'issue').sum())} issues, {len(outliers)} peer outliers"
    )
    return summary


def read_summary(out: Path) -> pd.DataFrame | None:
    path = out / "grader_summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, keep_default_na=False)
    return df


def read_samples(out: Path) -> pd.DataFrame | None:
    path = out / "spot_checks.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

_STATUS = {
    "issues": ("■", "Issues found", "critical"),
    "to review": ("!", "To review", "warning"),
    "ok": ("✓", "OK", "good"),
}


def _e(value) -> str:
    return (
        ""
        if value is None or (isinstance(value, float) and pd.isna(value))
        else html.escape(str(value))
    )


def adherence_section(
    summary: pd.DataFrame | None, checklist_href: str = "spot_checks.html"
) -> str:
    """The dashboard's "Rubric adherence" section (local dashboard only)."""
    if summary is None:
        return ""
    if summary.empty:
        body = '<p class="muted">No graded evaluations yet.</p>'
    else:
        rows = []
        for grader, g in summary.groupby("grader", sort=True):
            status = "issues" if (g["status"] == "issues").any() else (
                "to review" if (g["status"] == "to review").any() else ("ok" if (g["status"] == "ok").any() else "")
            )  # fmt: skip
            icon, label, tone = _STATUS.get(status, ("", "—", "muted"))
            detail = "".join(
                f"<li><b>{_e(r['problem'])}</b>{'' if str(r['shared']) == 'True' else ' <span class=muted>(only grader)</span>'}"
                f" · {r['graded']} graded · {r['reviewed']}/{r['samples']} checked"
                + (f" · <span class='badge critical'>{r['issues']} issue{'s' if int(r['issues']) != 1 else ''}</span>" if int(r["issues"]) else "")
                + (f" · {r['unexplained_adjustment']} adj. w/o comment" if int(r["unexplained_adjustment"]) else "")
                + (f" · {r['no_rubric']} no rubric item" if int(r["no_rubric"]) else "")
                + (f" · differs from peers: {_e(r['outliers'])}" if r["outliers"] else "")
                + "</li>"
                for _, r in g.iterrows()
            )  # fmt: skip
            rows.append(
                "<tr>"
                f"<td><b>{_e(grader)}</b></td>"
                f'<td class="num">{int(g["graded"].sum())}</td>'
                f'<td class="num">{int(g["reviewed"].sum())}/{int(g["samples"].sum())}</td>'
                f'<td class="num">{int(g["issues"].sum())}</td>'
                f'<td class="num">{int(g["unexplained_adjustment"].sum())}</td>'
                f'<td class="num">{int(g["no_rubric"].sum())}</td>'
                f'<td class="num">{int((g["outliers"] != "").sum())}</td>'
                f'<td><span class="badge {tone}">{icon} {label}</span></td>'
                f'<td class="small"><details><summary>by problem</summary><ul>{detail}</ul></details></td>'
                "</tr>"
            )
        heads = ("Grader", "Graded", "Checked", "Issues", "Adj. w/o comment", "No rubric item",
                 "Peer outliers", "Status", "Detail")  # fmt: skip
        body = (
            '<div class="scroll"><table><thead><tr>'
            + "".join(f'<th scope="col">{h}</th>' for h in heads)
            + f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )
    return (
        f'<h2>Rubric adherence</h2><p><a href="{_e(checklist_href)}">Open the spot-check list</a> '
        '<span class="muted small">(local only; never published)</span></p>'
        + body
        + "<p class=\"muted small\">Counts from Gradescope's Export Evaluations. “Peer outliers” compares a grader's "
        "rubric-item usage and mean score with all graders of the same problem together; problems with one grader "
        "get a larger random sample instead. A sample regraded since you checked it counts as unchecked.</p>"
    )


_CHECKLIST_SCRIPT = r"""
(function () {
  var KEY = 'spotcheck:' + document.body.dataset.exam;
  var samples = JSON.parse(document.getElementById('samples').textContent);
  var store = {};
  try { store = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
  function id(s) { return s.assignment_id + ':' + s.question_submission_id; }
  // A verdict saved in the browser wins over the processed file's unless the file's is newer.
  samples.forEach(function (s) {
    var local = store[id(s)];
    if (s.verdict && (!local || (local.reviewed_at || '') < s.reviewed_at)) {
      store[id(s)] = {verdict: s.verdict, note: s.note, reviewed_at: s.reviewed_at, score_seen: s.score_seen};
    }
  });
  function save() { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} }
  save();
  var list = document.getElementById('list'), onlyPending = document.getElementById('pending'),
      graderSel = document.getElementById('grader'), counts = document.getElementById('counts');
  var graders = Array.from(new Set(samples.map(function (s) { return s.grader; }))).sort();
  graders.forEach(function (g) { var o = document.createElement('option'); o.value = o.textContent = g; graderSel.appendChild(o); });
  function stale(s, v) { return v && v.score_seen !== '' && v.score_seen !== undefined && Number(v.score_seen) !== Number(s.score); }
  function state(s) { var v = store[id(s)]; return !v || !v.verdict ? 'pending' : (stale(s, v) ? 'changed' : v.verdict); }
  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function render() {
    list.textContent = '';
    var n = {pending: 0, changed: 0, ok: 0, issue: 0};
    samples.forEach(function (s) { n[state(s)]++; });
    counts.textContent = samples.length + ' samples · ' + n.ok + ' OK · ' + n.issue + ' issues · ' +
      (n.pending + n.changed) + ' to check' + (n.changed ? ' (' + n.changed + ' regraded since checked)' : '');
    var group = null, ul = null;
    samples.forEach(function (s) {
      var st = state(s);
      if (onlyPending.checked && st !== 'pending' && st !== 'changed') return;
      if (graderSel.value && s.grader !== graderSel.value) return;
      var g = s.grader + ' — ' + s.problem;
      if (g !== group) {
        group = g;
        list.appendChild(el('h3', {}, g));
        ul = el('ul', {class: 'cards'});
        list.appendChild(ul);
      }
      var li = el('li', {class: 'card ' + st});
      var head = el('div', {class: 'head'});
      var url = 'https://www.gradescope.com/courses/' + s.course + (s.question_id
        ? '/questions/' + s.question_id + '/submissions/' + s.question_submission_id + '/grade'
        : '/assignments/' + s.assignment_id + '/submissions');
      var a = el('a', {href: url, target: '_blank', rel: 'noopener'}, 'Open ' + s.problem + ' (' + s.version + ') in Gradescope');
      head.appendChild(a);
      head.appendChild(el('span', {class: 'score'}, ' ' + Number(s.score) + '/' + Number(s.max_points) + ' pts'));
      li.appendChild(head);
      li.appendChild(el('div', {class: 'reasons small'}, 'Picked: ' + s.reasons));
      var items = []; try { items = JSON.parse(s.items || '[]'); } catch (e) {}
      var meta = (items.length ? 'Rubric items: ' + items.join(' | ') : 'No rubric item applied') +
        (s.adjustment && Number(s.adjustment) ? ' · adjustment ' + Number(s.adjustment) : '') +
        (s.has_comment === 'True' ? ' · has comment' : '');
      li.appendChild(el('div', {class: 'small muted'}, meta));
      var v = store[id(s)] || {};
      var bar = el('div', {class: 'actions'});
      [['ok', '✓ OK'], ['issue', '■ Issue'], ['', 'Clear']].forEach(function (b) {
        var btn = el('button', {type: 'button', 'aria-pressed': String(v.verdict === b[0] && b[0] !== '')}, b[1]);
        btn.addEventListener('click', function () {
          var cur = store[id(s)] || {};
          store[id(s)] = {verdict: b[0], note: cur.note || '', reviewed_at: new Date().toISOString(), score_seen: String(s.score)};
          save(); render();
        });
        bar.appendChild(btn);
      });
      var note = el('input', {type: 'text', placeholder: 'Note (what was wrong, who was told)', 'aria-label': 'Note'});
      note.value = v.note || '';
      note.addEventListener('change', function () {
        var cur = store[id(s)] || {verdict: '', score_seen: String(s.score)};
        cur.note = note.value; cur.reviewed_at = new Date().toISOString();
        store[id(s)] = cur; save(); render();
      });
      bar.appendChild(note);
      if (st === 'changed') bar.appendChild(el('span', {class: 'badge warning'}, 'Regraded since checked'));
      li.appendChild(bar);
      ul.appendChild(li);
    });
    if (!list.children.length) list.appendChild(el('p', {class: 'muted'}, 'Nothing to show.'));
  }
  document.getElementById('export').addEventListener('click', function () {
    var cols = ['assignment_id', 'question_submission_id', 'verdict', 'note', 'reviewed_at', 'score_seen'];
    var q = function (x) { x = String(x === undefined ? '' : x); return /[",\n]/.test(x) ? '"' + x.replace(/"/g, '""') + '"' : x; };
    var lines = [cols.join(',')];
    samples.forEach(function (s) {
      var v = store[id(s)];
      if (!v) return;
      lines.push([s.assignment_id, s.question_submission_id, v.verdict, v.note, v.reviewed_at, v.score_seen].map(q).join(','));
    });
    var blob = new Blob([lines.join('\n') + '\n'], {type: 'text/csv'});
    var a = el('a', {href: URL.createObjectURL(blob), download: document.body.dataset.exam + '-spot-check-verdicts.csv'});
    document.body.appendChild(a); a.click(); a.remove();
  });
  onlyPending.addEventListener('change', render);
  graderSel.addEventListener('change', render);
  render();
})();
"""


def render_checklist(
    exam_key: str, title: str, samples: pd.DataFrame, fetched_at: datetime
) -> str:
    """The self-contained spot-check page (no external requests; links out to Gradescope only)."""
    cols = SAMPLE_COLUMNS + ["verdict", "note", "reviewed_at", "score_seen"]
    data = (
        samples.reindex(columns=cols)
        .astype(object)
        .where(samples.reindex(columns=cols).notna(), "")
    )
    payload = json.dumps(data.astype(str).to_dict("records")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)} — spot checks</title>
<style>
:root {{ --bg: #f2f2f2; --panel: #fff; --ink: #1d1029; --muted: #6b6b6b; --line: #d6d6d6; --accent: #57068c;
  --good: #1a7f37; --warning: #9a6700; --critical: #cf222e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #17121c; --panel: #221a2a; --ink: #f1ecf6; --muted: #a99fb3;
  --line: #3d3347; --accent: #a77bd0; --good: #4ac26b; --warning: #d4a72c; --critical: #ff7b72; }} }}
body {{ margin: 0; font: 14px/1.45 ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: var(--bg); color: var(--ink); }}
header {{ padding: 16px; background: #57068c; color: #fff; }}
header h1 {{ margin: 0 0 4px; font-size: 1.35rem; }}
main {{ padding: 16px; max-width: 1100px; margin: 0 auto; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 8px; }}
.muted {{ color: var(--muted); }} .small {{ font-size: .85em; }}
h3 {{ margin: 18px 0 6px; font-size: 1rem; }}
ul.cards {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-left: 4px solid var(--line);
  border-radius: 8px; padding: 8px 10px; }}
.card.ok {{ border-left-color: var(--good); }} .card.issue {{ border-left-color: var(--critical); }}
.card.changed {{ border-left-color: var(--warning); }}
.card a {{ color: var(--accent); font-weight: 600; }}
.actions {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 6px; }}
.actions input {{ flex: 1 1 260px; font: inherit; padding: 3px 6px; background: var(--panel); color: var(--ink);
  border: 1px solid var(--line); border-radius: 6px; }}
button {{ font: inherit; padding: 3px 10px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--panel); color: var(--ink); cursor: pointer; }}
button[aria-pressed="true"] {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.badge {{ font-size: .85em; font-weight: 600; }} .badge.warning {{ color: var(--warning); }}
</style>
</head>
<body data-exam="{_e(exam_key)}">
<header>
  <h1>{_e(title)} — rubric spot checks</h1>
  <div>Evaluations fetched {fetched_at.strftime("%a %b %-d %H:%M")} · verdicts are saved in this browser</div>
</header>
<main>
<div class="controls">
  <span id="counts"></span>
  <label><input type="checkbox" id="pending" checked> Only unchecked</label>
  <label>Grader <select id="grader"><option value="">all</option></select></label>
  <button type="button" id="export">Export verdicts</button>
</div>
<p class="muted small">Open each sample in Gradescope, compare the grading with the rubric, and mark it OK or Issue
(fix it in Gradescope or tell the grader; say which in the note). “Export verdicts” saves
<code>{_e(exam_key)}-spot-check-verdicts.csv</code> to Downloads; the dashboard picks it up on its next refresh.</p>
<div id="list"></div>
</main>
<script type="application/json" id="samples">{payload}</script>
<script>{_CHECKLIST_SCRIPT}</script>
</body>
</html>
"""
