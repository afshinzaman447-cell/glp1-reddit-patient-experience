"""
GLP-1 Reddit Patient Record Builder

Reads Arctic Shift Reddit post/comment JSONL files and creates:
1. Contribution-level data: one row per post or comment, attributed only to
   the person who wrote it.
2. Patient-level records: pseudonymised, heuristic self-reported.
3. A random manual-validation subset.
4. A Markdown build summary, including a Cohort Flow section with the counts
   for every box of the dissertation flowchart.

Important:
- Reddit users are not verified patients.
- Indication and treatment-use labels are heuristic keyword-based signals.
- Do not treat these records as clinical data.
- Set GLP1_HASH_SALT as an environment variable before running.
- Semaglutide is deliberately out of scope (covered by a partner project).

Example:
    export GLP1_HASH_SALT="replace-with-a-long-random-secret"
    python scraper_3.py --output-dir glp1_patient_build --require-obesity-signal
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import logging
import os
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

CONFIG: dict[str, Any] = {
    "builder_version": "v3_pricing_qol_thread_context",
    "arctic_shift_files": [
        {
            "subreddit": "liraglutide",
            "source_drug": "liraglutide",
            "posts_file": "r_liraglutide_posts.jsonl",
            "comments_file": "r_liraglutide_comments.jsonl",
        },
        {
            "subreddit": "mounjaro",
            "source_drug": "tirzepatide",
            "posts_file": "r_mounjaro_posts.jsonl",
            "comments_file": "r_mounjaro_comments.jsonl",
        },
        {
            "subreddit": "trulicity",
            "source_drug": "dulaglutide",
            "posts_file": "r_trulicity_posts.jsonl",
            "comments_file": "r_trulicity_comments.jsonl",
        },
    ],
    "date_filters": {
        "liraglutide": "2014-12-23",
        "tirzepatide": "2022-05-13",
        "dulaglutide": "2014-09-18",
    },
    "output_dir": "glp1_patient_build",
    "contributions_output": "glp1_reddit_contributions.csv",
    "patients_output": "glp1_reddit_patients.csv",
    "patient_validation_output": "patient_identification_validation_subset.csv",
    "build_summary_output": "build_summary.md",
    "patients_per_drug": 400,
    "min_contributions_per_patient": 1,
    "min_contribution_chars": 20,
    "max_patient_text_chars": 50000,
    "manual_validation_per_drug": 15,
    "random_seed": 42,
    "require_obesity_signal": False,
    "hash_salt": "",
    # Downstream flowchart values (Boxes 5-7). These come from the analyser
    # outputs (summary_report.md) and are stored here only so the flowchart
    # counts live in one editable place. Update them after any analyser re-run.
    "flow_downstream": {
        "level_a_b_runs_final_schema": 2400,
        "patients_any_switch": 119,
        "patients_side_effect_switch_level_b": 39,
        "patients_level_c_verified": 26,
        "deep_dive_runs": 27,
        "validation_per_task": 60,
        "validation_outputs_reviewed": 120,
    },
}


# ---------------------------------------------------------------------------
# COHORT FLOW COUNTERS (Boxes 1-4 of the flowchart, computed live)
# ---------------------------------------------------------------------------

FLOW_COUNTS = {
    "raw_posts": 0,
    "raw_comments": 0,
    "clean_posts": 0,
    "clean_comments": 0,
    "preprocessed": 0,
    "eligible": 0,
}


# ---------------------------------------------------------------------------
# TERMINOLOGY
# ---------------------------------------------------------------------------

DRUG_TERMS: dict[str, list[str]] = {
    "liraglutide": ["saxenda", "liraglutide", "victoza"],
    "tirzepatide": ["mounjaro", "tirzepatide", "zepbound"],
    "dulaglutide": ["trulicity", "dulaglutide"],
}

ALL_DRUG_TERMS = sorted(
    {term for terms in DRUG_TERMS.values() for term in terms},
    key=len,
    reverse=True,
)

FIRST_PERSON_RE = re.compile(
    r"\b(i|i'm|im|i am|i've|ive|i'd|id|me|my|mine|myself|we|our|ours)\b",
    flags=re.IGNORECASE,
)

DOSE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|milligrams?)\b",
    flags=re.IGNORECASE,
)

START_STOP_SWITCH_RE = re.compile(
    r"\b("
    r"started|start|restarted|restart|stopped|stop|quit|switched|switching|"
    r"moved from|went from|titrated|titrating|increased|decreased|"
    r"taking|take|took|inject|injected|injecting|on|"
    r"prescribed|prescription|plateaued|plateau|stalled|crossover|bridge|"
    r"weaned|weaning|reduced|reducing"
    r")\b",
    flags=re.IGNORECASE,
)

EXPERIENCE_TERMS = [
    "my dose",
    "my injection",
    "my shot",
    "i inject",
    "i injected",
    "i take",
    "i took",
    "i started",
    "i restarted",
    "i stopped",
    "i quit",
    "i switched",
    "i moved from",
    "i went from",
    "i'm on",
    "i am on",
    "i've been on",
    "i was prescribed",
    "prescribed",
    "my prescription",
    "my doctor",
    "doctor prescribed",
    "pharmacy",
    "side effect",
    "side effects",
    "nausea",
    "nauseous",
    "vomit",
    "vomiting",
    "constipation",
    "diarrhea",
    "diarrhoea",
    "appetite",
    "weight loss",
    "lost weight",
    "plateau",
    "pen",
    "needle",
    "injection",
]

OBESITY_TERMS = [
    "weight loss",
    "lose weight",
    "lost weight",
    "losing weight",
    "obesity",
    "obese",
    "overweight",
    "bmi",
    "body mass",
    "goal weight",
    "starting weight",
    "current weight",
    "pounds down",
    "lbs down",
    "kg down",
    "calorie",
    "calories",
    "appetite",
    "cravings",
]

DIABETES_TERMS = [
    "diabetes",
    "diabetic",
    "type 2",
    "type 2 diabetes",
    "t2d",
    "t2dm",
    "a1c",
    "hba1c",
    "blood sugar",
    "glucose",
    "insulin",
    "metformin",
    "hypoglycemia",
    "hypoglycaemia",
    "blood glucose",
]

PRICING_ACCESS_TERMS = [
    "cost",
    "price",
    "expensive",
    "afford",
    "insurance",
    "copay",
    "co-pay",
    "deductible",
    "out of pocket",
    "prior authorization",
    "pre-authorization",
    "denied",
    "coverage",
    "covered",
    "ira",
    "inflation reduction act",
    "medicare",
    "medicaid",
    "savings card",
    "coupon",
    "patient assistance",
    "goodrx",
    "cash pay",
    "list price",
]

SHORTAGE_TERMS = [
    "shortage",
    "out of stock",
    "backorder",
    "back order",
    "in stock",
    "pharmacy called",
    "couldn't find",
    "can't find",
    "no supply",
    "rationing",
    "on hold",
]

QOL_ADL_TERMS = [
    "energy levels",
    "energy",
    "brain fog",
    "sleep",
    "exercise",
    "gym",
    "work",
    "mobility",
    "walking",
    "stairs",
    "daily life",
    "activities",
    "quality of life",
    "mental health",
    "confidence",
    "self-esteem",
    "clothes",
    "clothing",
    "travel",
]

SEVERE_SAFETY_TERMS = [
    "gastroparesis",
    "stomach paralysis",
    "bowel obstruction",
    "ileus",
    "pancreatitis",
    "gallbladder",
    "gallstone",
    "thyroid",
    "tumor",
    "tumour",
    "suicidal",
    "suicide",
    "self harm",
    "self-harm",
    "depression",
    "anxiety",
    "hospitalized",
    "hospitalised",
    "er visit",
    "emergency room",
]

BOT_ACCOUNTS = {
    "AutoModerator",
    "reddit",
    "sneakpeek_bot",
    "timee_bot",
    "RemindMeBot",
    "WikiTextBot",
    "TotesMessenger",
}

BOT_PREFIX_RE = re.compile(
    r"(^|[_-])(auto|bot|automod|remind|alert|wiki|notify|messenger|helper|fetch)([_-]|$)",
    flags=re.IGNORECASE,
)

BOT_SUFFIX_RE = re.compile(r"Bot$")

MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
REDDIT_MARKUP_RE = re.compile(r"(^|\s)(>+|#{1,6}|\*{1,3}|`{1,3})(?=\S)")
WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------------

def parse_ts(date_str: str | None) -> float | None:
    """Convert YYYY-MM-DD into a UTC Unix timestamp."""
    if not date_str:
        return None

    dt = datetime.fromisoformat(date_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.timestamp()


def ts_to_iso(ts: Any) -> str:
    """Convert a Unix timestamp to an ISO-8601 UTC date-time string."""
    if ts in (None, "", 0, "0"):
        return ""

    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return ""


def stable_author_hash(author: str, cfg: dict[str, Any]) -> str:
    """Create a consistent pseudonymous identifier for a Reddit account."""
    salt = str(cfg.get("hash_salt", ""))

    if not salt:
        raise ValueError(
            "No hash salt configured. Set GLP1_HASH_SALT or pass --hash-salt."
        )

    normalized = (author or "").strip().lower()
    digest = hashlib.sha256(
        f"{salt}:{normalized}".encode("utf-8")
    ).hexdigest()

    return digest[:16]


def is_bot_or_deleted_author(author: str) -> bool:
    """Return True for deleted, blank, or likely automated accounts."""
    author = (author or "").strip()

    if not author or author.lower() == "[deleted]":
        return True

    if author in BOT_ACCOUNTS:
        return True

    if BOT_PREFIX_RE.search(author):
        return True

    if BOT_SUFFIX_RE.search(author):
        return True

    return False


def clean_text(text: Any) -> str:
    """Remove simple Reddit/HTML markup, URLs, and repeated whitespace."""
    if text is None:
        return ""

    text = html.unescape(str(text))
    text = MARKDOWN_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub("", text)
    text = REDDIT_MARKUP_RE.sub(" ", text)
    text = text.replace("\r", " ").replace("\n", " ")

    return WHITESPACE_RE.sub(" ", text).strip()


@lru_cache(maxsize=None)
def _compiled_terms(terms: tuple[str, ...]) -> tuple:
    """Compile word-boundary patterns once per term list (v3 speed-up)."""
    return tuple(
        (term, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE))
        for term in terms
    )


def term_present(text: str, term: str) -> bool:
    """Match a term with boundaries to avoid partial-word matches."""
    return bool(
        re.search(
            rf"(?<!\w){re.escape(term)}(?!\w)",
            text,
            flags=re.IGNORECASE,
        )
    )


def matched_terms(text: str, terms: list[str]) -> list[str]:
    """Return all unique terms detected in text (cached compiled regexes)."""
    return [term for term, rx in _compiled_terms(tuple(terms)) if rx.search(text)]


def permalink_from_raw(raw: dict[str, Any]) -> str:
    """Convert relative Reddit permalinks to absolute URLs."""
    permalink = str(raw.get("permalink") or "").strip()

    if permalink and not permalink.startswith(("http://", "https://")):
        return "https://www.reddit.com" + permalink

    return permalink


# ---------------------------------------------------------------------------
# JSONL READER
# ---------------------------------------------------------------------------

def iter_jsonl(filepath: str | Path) -> Iterator[dict[str, Any]]:
    """Stream JSONL, JSONL.GZ, or JSONL.ZST records."""
    path = Path(filepath).expanduser()

    if not path.exists():
        log.warning("File not found: %s — skipping", path)
        return

    if path.suffix == ".zst":
        try:
            import zstandard as zstd
        except ImportError:
            log.error(
                "Install zstandard before reading .zst files: pip install zstandard"
            )
            return

        with path.open("rb") as file_handle:
            decompressor = zstd.ZstdDecompressor()

            with decompressor.stream_reader(file_handle) as reader:
                stream = io.TextIOWrapper(
                    reader,
                    encoding="utf-8",
                    errors="replace",
                )
                yield from _iter_json_lines(stream, path)

        return

    if path.suffix == ".gz":
        with gzip.open(
            path,
            "rt",
            encoding="utf-8",
            errors="replace",
        ) as file_handle:
            yield from _iter_json_lines(file_handle, path)

        return

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file_handle:
        yield from _iter_json_lines(file_handle, path)


def _iter_json_lines(
    lines: Iterable[str],
    path: Path,
) -> Iterator[dict[str, Any]]:
    """Yield valid JSON objects and count malformed lines."""
    bad_lines = 0

    for line in lines:
        line = line.strip()

        if not line:
            continue

        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1

    if bad_lines:
        log.warning(
            "%s: skipped %s malformed JSON lines",
            path.name,
            bad_lines,
        )


# ---------------------------------------------------------------------------
# CLASSIFICATION
# ---------------------------------------------------------------------------

def classify_indication(text: str) -> str:
    """
    Assign a keyword-based indication signal.

    This is not a clinical diagnosis or verified indication.
    """
    has_obesity_signal = bool(matched_terms(text, OBESITY_TERMS))
    has_diabetes_signal = bool(matched_terms(text, DIABETES_TERMS))

    if has_obesity_signal and has_diabetes_signal:
        return "mixed_obesity_diabetes"

    if has_obesity_signal:
        return "obesity_or_weight_loss"

    if has_diabetes_signal:
        return "diabetes"

    return "unclear"


def self_report_confidence(text: str, source_drug: str) -> str:
    """
    Estimate confidence that the author personally uses a GLP-1 medicine.

    high:
        First-person language + drug mention + dose OR treatment action.
    medium:
        First-person language + drug mention + user-experience signal.
    low:
        First-person language + drug mention only.
    none:
        Does not meet a basic self-report pattern.
    """
    text_lower = text.lower()

    source_drug_mentioned = bool(
        matched_terms(text_lower, DRUG_TERMS.get(source_drug, []))
    )

    any_glp1_mentioned = bool(
        matched_terms(text_lower, ALL_DRUG_TERMS)
    )

    first_person = bool(FIRST_PERSON_RE.search(text_lower))
    dose = bool(DOSE_RE.search(text_lower))
    treatment_action = bool(START_STOP_SWITCH_RE.search(text_lower))
    experience = bool(matched_terms(text_lower, EXPERIENCE_TERMS))

    drug_mentioned = source_drug_mentioned or any_glp1_mentioned

    if first_person and drug_mentioned and (dose or treatment_action):
        return "high"

    if first_person and drug_mentioned and experience:
        return "medium"

    if first_person and drug_mentioned:
        return "low"

    return "none"


def is_eligible_self_report(confidence: str) -> bool:
    """Use high/medium confidence contributions in the main cohort."""
    return confidence in {"high", "medium"}


# ---------------------------------------------------------------------------
# REDDIT RECORD EXTRACTION
# ---------------------------------------------------------------------------

def reddit_post_id_from_comment(raw: dict[str, Any]) -> str:
    """Extract parent submission ID from a Reddit comment record."""
    link_id = str(raw.get("link_id") or "")

    if link_id.startswith("t3_"):
        return link_id.removeprefix("t3_")

    parent_id = str(raw.get("parent_id") or "")

    if parent_id.startswith("t3_"):
        return parent_id.removeprefix("t3_")

    return ""


def extract_post_contribution(
    raw: dict[str, Any],
    subreddit: str,
    source_drug: str,
) -> dict[str, Any] | None:
    """Create one contribution record from one Reddit submission."""
    author = (raw.get("author") or "").strip()

    if is_bot_or_deleted_author(author):
        return None

    post_id = str(raw.get("id") or "").strip()

    if not post_id:
        return None

    title = clean_text(raw.get("title", ""))
    selftext_raw = raw.get("selftext", "")

    if str(selftext_raw).strip().lower() in {"[deleted]", "[removed]"}:
        selftext_raw = ""

    selftext = clean_text(selftext_raw)

    text_clean = " ".join(
        part for part in [title, selftext] if part
    ).strip()

    if not text_clean:
        return None

    created_utc = raw.get("created_utc") or raw.get("created") or 0

    return {
        "contribution_id": f"post_{post_id}",
        "post_id": post_id,
        "comment_id": "",
        "kind": "post",
        "subreddit": subreddit,
        "source_drug": source_drug,
        "author": author,  # used only for hashing, dropped before export
        "author_hash": "",
        "created_utc": created_utc,
        "created_date": ts_to_iso(created_utc),
        "score": raw.get("score", 0) or 0,
        "permalink": permalink_from_raw(raw),
        "parent_post_title": "",
        "title_clean": title,
        "selftext_clean": selftext,
        "text_clean": text_clean,
    }


def extract_comment_contribution(
    raw: dict[str, Any],
    subreddit: str,
    source_drug: str,
    post_lookup: dict[str, str],
) -> dict[str, Any] | None:
    """Create one contribution record from one Reddit comment.

    v3: attaches the parent post's title (thread context) when available.
    """
    author = (raw.get("author") or "").strip()

    if is_bot_or_deleted_author(author):
        return None

    comment_id = str(raw.get("id") or "").strip()

    if not comment_id:
        return None

    body_raw = raw.get("body", "")

    if str(body_raw).strip().lower() in {"", "[deleted]", "[removed]"}:
        return None

    body = clean_text(body_raw)

    if not body:
        return None

    created_utc = raw.get("created_utc") or raw.get("created") or 0
    parent_post_id = reddit_post_id_from_comment(raw)

    return {
        "contribution_id": f"comment_{comment_id}",
        "post_id": parent_post_id,
        "comment_id": comment_id,
        "kind": "comment",
        "subreddit": subreddit,
        "source_drug": source_drug,
        "author": author,  # used only for hashing, dropped before export
        "author_hash": "",
        "created_utc": created_utc,
        "created_date": ts_to_iso(created_utc),
        "score": raw.get("score", 0) or 0,
        "permalink": permalink_from_raw(raw),
        "parent_post_title": post_lookup.get(parent_post_id, ""),
        "title_clean": "",
        "selftext_clean": "",
        "text_clean": body,
    }


# ---------------------------------------------------------------------------
# LOAD CONTRIBUTIONS
# ---------------------------------------------------------------------------

def load_contributions(cfg: dict[str, Any]) -> pd.DataFrame:
    """Read all configured post and comment files into one dataframe."""
    rows: list[dict[str, Any]] = []
    min_chars = int(cfg["min_contribution_chars"])

    # Reset flow counters so repeated calls never double-count.
    for key in FLOW_COUNTS:
        FLOW_COUNTS[key] = 0

    for source in cfg["arctic_shift_files"]:
        subreddit = source["subreddit"]
        source_drug = source["source_drug"]
        cutoff_ts = parse_ts(
            cfg["date_filters"].get(source_drug)
        )

        # Phase 1: posts (also builds the title lookup for thread context).
        post_lookup: dict[str, str] = {}

        posts_path = source.get("posts_file")
        if posts_path and Path(posts_path).expanduser().exists():
            for raw in tqdm(
                iter_jsonl(Path(posts_path).expanduser()),
                desc=f"r/{subreddit} posts",
            ):
                FLOW_COUNTS["raw_posts"] += 1
                row = extract_post_contribution(raw, subreddit, source_drug)
                if not row:
                    continue
                FLOW_COUNTS["clean_posts"] += 1
                post_lookup[row["post_id"]] = row["title_clean"]
                rows.append(row)
        else:
            log.warning("r/%s: posts file not found — skipping", subreddit)

        # Phase 2: comments, enriched with parent post titles.
        comments_path = source.get("comments_file")
        if comments_path and Path(comments_path).expanduser().exists():
            for raw in tqdm(
                iter_jsonl(Path(comments_path).expanduser()),
                desc=f"r/{subreddit} comments",
            ):
                FLOW_COUNTS["raw_comments"] += 1
                row = extract_comment_contribution(
                    raw, subreddit, source_drug, post_lookup
                )
                if not row:
                    continue
                FLOW_COUNTS["clean_comments"] += 1
                rows.append(row)
        else:
            log.warning("r/%s: comments file not found — skipping", subreddit)

        log.info(
            "r/%s: %s post titles available for thread context",
            subreddit,
            len(post_lookup),
        )

    # Shared enrichment pass (posts and comments).
    enriched: list[dict[str, Any]] = []

    for row in tqdm(rows, desc="Enriching contributions"):
        try:
            if (
                cutoff_ts_for(row, cfg)
                and row["created_utc"]
                and float(row["created_utc"]) < cutoff_ts_for(row, cfg)
            ):
                continue
        except (TypeError, ValueError):
            continue

        if len(row["text_clean"]) < min_chars:
            continue

        FLOW_COUNTS["preprocessed"] += 1

        row["author_hash"] = stable_author_hash(row["author"], cfg)

        row["self_report_confidence"] = self_report_confidence(
            row["text_clean"], row["source_drug"],
        )

        row["likely_self_reported_user"] = is_eligible_self_report(
            row["self_report_confidence"]
        )

        if row["likely_self_reported_user"]:
            FLOW_COUNTS["eligible"] += 1

        row["indication_label"] = classify_indication(row["text_clean"])

        row["drug_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], ALL_DRUG_TERMS)
        )
        row["obesity_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], OBESITY_TERMS)
        )
        row["diabetes_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], DIABETES_TERMS)
        )
        row["pricing_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], PRICING_ACCESS_TERMS)
        )
        row["shortage_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], SHORTAGE_TERMS)
        )
        row["qol_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], QOL_ADL_TERMS)
        )
        row["severe_safety_terms_found"] = "; ".join(
            matched_terms(row["text_clean"], SEVERE_SAFETY_TERMS)
        )

        row["word_count"] = len(row["text_clean"].split())
        row["builder_version"] = cfg["builder_version"]

        enriched.append(row)

    df = pd.DataFrame(enriched)

    if df.empty:
        return df

    # Ethics (v3): usernames never leave this function.
    df = df.drop(columns=["author"], errors="ignore")

    df = (
        df.drop_duplicates(subset=["contribution_id"])
        .sort_values(
            ["source_drug", "author_hash", "created_utc", "kind"]
        )
        .reset_index(drop=True)
    )

    return df


def cutoff_ts_for(row: dict[str, Any], cfg: dict[str, Any]) -> float | None:
    """Per-source-drug approval-date cutoff as a Unix timestamp."""
    return parse_ts(cfg["date_filters"].get(row["source_drug"]))


# ---------------------------------------------------------------------------
# PATIENT RECORD CONSTRUCTION
# ---------------------------------------------------------------------------

def build_patient_records(
    df_contributions: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Aggregate qualifying contributions into pseudonymous patient records."""
    if df_contributions.empty:
        return pd.DataFrame()

    eligible = df_contributions[
        df_contributions["likely_self_reported_user"]
    ].copy()

    if bool(cfg.get("require_obesity_signal", False)):
        eligible = eligible[
            eligible["indication_label"].isin(
                ["obesity_or_weight_loss", "mixed_obesity_diabetes"]
            )
        ].copy()

    if eligible.empty:
        return pd.DataFrame()

    patient_rows: list[dict[str, Any]] = []

    max_chars = int(cfg["max_patient_text_chars"])
    random_seed = int(cfg["random_seed"])
    min_contributions = int(cfg["min_contributions_per_patient"])
    patients_per_drug = int(cfg["patients_per_drug"])

    for source_drug, drug_df in eligible.groupby("source_drug", sort=True):
        contribution_counts = drug_df.groupby("author_hash").size()

        eligible_hashes = sorted(
            contribution_counts[
                contribution_counts >= min_contributions
            ].index.tolist()
        )

        if not eligible_hashes:
            log.warning(
                "No eligible authors for %s after filtering", source_drug,
            )
            continue

        sample_n = min(patients_per_drug, len(eligible_hashes))

        sampled_hashes = (
            pd.Series(eligible_hashes)
            .sample(n=sample_n, random_state=random_seed)
            .tolist()
        )

        for author_hash in sampled_hashes:
            author_rows = drug_df[
                drug_df["author_hash"] == author_hash
            ].sort_values(["created_utc", "kind"])

            if author_rows.empty:
                continue

            indication_counts = Counter(
                author_rows["indication_label"].tolist()
            )
            confidence_counts = Counter(
                author_rows["self_report_confidence"].tolist()
            )

            all_drug_terms = sorted(
                {
                    term.strip()
                    for value in author_rows["drug_terms_found"]
                    for term in str(value).split(";")
                    if term.strip()
                }
            )

            patient_parts: list[str] = []

            for _, row in author_rows.iterrows():
                date = str(row.get("created_date", ""))[:10]
                kind = str(row["kind"]).upper()
                prefix = f"[{kind} {date}]"

                if row["kind"] == "post" and row["title_clean"]:
                    content = (
                        f"Title: {row['title_clean']} | "
                        f"Text: {row['selftext_clean']}"
                    ).strip()
                else:
                    parent_title = str(
                        row.get("parent_post_title", "") or ""
                    ).strip()
                    if parent_title:
                        #  thread context for otherwise-context-free replies.
                        content = (
                            f"[reply to post: {parent_title}] "
                            f"{row['text_clean']}"
                        )
                    else:
                        content = str(row["text_clean"])

                patient_parts.append(f"{prefix} {content}")

            patient_text = " ||| ".join(patient_parts)

            if len(patient_text) > max_chars:
                patient_text = (
                    patient_text[:max_chars]
                    .rsplit(" ", 1)[0]
                    + " ..."
                )

            patient_rows.append(
                {
                    "global_patient_id": author_hash,
                    "cohort_patient_id": f"{source_drug}_{author_hash}",
                    "author_hash": author_hash,
                    "source_drug": source_drug,
                    "source_subreddits": "; ".join(
                        sorted(author_rows["subreddit"].unique())
                    ),
                    "drug_terms_seen": "; ".join(all_drug_terms),
                    "primary_indication_label": (
                        indication_counts.most_common(1)[0][0]
                    ),
                    "indication_labels_seen": "; ".join(
                        sorted(indication_counts.keys())
                    ),
                    "self_report_confidence_seen": "; ".join(
                        sorted(confidence_counts.keys())
                    ),
                    "contribution_count": len(author_rows),
                    "post_count": int((author_rows["kind"] == "post").sum()),
                    "comment_count": int(
                        (author_rows["kind"] == "comment").sum()
                    ),
                    "first_contribution_date": str(
                        author_rows["created_date"].iloc[0]
                    )[:10],
                    "last_contribution_date": str(
                        author_rows["created_date"].iloc[-1]
                    )[:10],
                    "total_word_count": int(author_rows["word_count"].sum()),
                    "avg_score": round(float(author_rows["score"].mean()), 1),
                    "permalinks": " | ".join(
                        author_rows["permalink"].dropna().astype(str).tolist()
                    ),
                    "source_contribution_ids": " | ".join(
                        author_rows["contribution_id"].tolist()
                    ),
                    "patient_text": patient_text,
                    "builder_version": cfg["builder_version"],
                }
            )

    df_patients = pd.DataFrame(patient_rows)

    if df_patients.empty:
        return df_patients

    return (
        df_patients.sort_values(["source_drug", "cohort_patient_id"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# EXPORTS AND VALIDATION
# ---------------------------------------------------------------------------

def make_validation_subset(
    df_patients: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Sample patient records for manual assessment of filter validity."""
    if df_patients.empty:
        return pd.DataFrame()

    samples: list[pd.DataFrame] = []
    per_drug = int(cfg["manual_validation_per_drug"])
    seed = int(cfg["random_seed"])

    for source_drug, group in df_patients.groupby("source_drug", sort=True):
        sample_n = min(per_drug, len(group))
        samples.append(group.sample(n=sample_n, random_state=seed))

    validation = pd.concat(samples, ignore_index=True)

    validation = validation[
        [
            "cohort_patient_id",
            "global_patient_id",
            "source_drug",
            "drug_terms_seen",
            "primary_indication_label",
            "self_report_confidence_seen",
            "contribution_count",
            "patient_text",
            "permalinks",
        ]
    ].copy()

    validation["review_is_likely_user"] = ""
    validation["review_has_obesity_signal"] = ""
    validation["review_confidence_correct"] = ""
    validation["review_notes"] = ""

    return validation


def write_summary(
    df_contributions: pd.DataFrame,
    df_patients: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
) -> None:
    """Write a concise Markdown build report, including cohort flow counts."""
    lines = [
        "# GLP-1 Reddit Patient Build Summary",
        "",
        "Important limitation: records are heuristic self-reports from "
        "Reddit, not verified clinical patient records.",
        "",
        f"Builder version: {cfg.get('builder_version', '')}",
        f"Require obesity signal: {bool(cfg.get('require_obesity_signal', False))}",
        f"Contributions loaded: {len(df_contributions)}",
        f"Patient records built: {len(df_patients)}",
        "",
        "## Contributions by Source Drug",
    ]

    if not df_contributions.empty:
        contribution_counts = (
            df_contributions.groupby(["source_drug", "kind"])
            .size()
            .unstack(fill_value=0)
        )
        lines.append(contribution_counts.to_markdown())
    else:
        lines.append("No contributions loaded.")

    lines.extend(["", "## Self-Report Confidence"])

    if not df_contributions.empty:
        confidence_counts = (
            df_contributions.groupby(["source_drug", "self_report_confidence"])
            .size()
            .unstack(fill_value=0)
        )
        lines.append(confidence_counts.to_markdown())
    else:
        lines.append("No confidence labels available.")

    lines.extend(["", "## Signal Coverage (contributions with >=1 term)"])

    if not df_contributions.empty:
        signal_columns = [
            ("pricing_terms_found", "Pricing/access (IRA)"),
            ("shortage_terms_found", "Supply shortage"),
            ("qol_terms_found", "Quality of life / ADL"),
            ("severe_safety_terms_found", "Severe/rare safety"),
        ]
        signal_rows = []
        for column, label in signal_columns:
            for drug, group in df_contributions.groupby("source_drug"):
                signal_rows.append(
                    {
                        "signal": label,
                        "source_drug": drug,
                        "contributions": int(
                            (group[column].fillna("") != "").sum()
                        ),
                    }
                )
        lines.append(pd.DataFrame(signal_rows).to_markdown(index=False))
    else:
        lines.append("No signal coverage available.")

    lines.extend(["", "## Patients by Source Drug and Indication"])

    if not df_patients.empty:
        patient_counts = (
            df_patients.groupby(["source_drug", "primary_indication_label"])
            .size()
            .reset_index(name="patients")
        )
        lines.append(patient_counts.to_markdown(index=False))
    else:
        lines.append("No patient records built.")

    # ----- Cohort Flow (flowchart counts) -----
    eligible_df = df_contributions[
        df_contributions["likely_self_reported_user"]
    ]
    eligible_authors = (
        eligible_df.groupby("source_drug")["author_hash"].nunique()
    )
    fd = cfg.get("flow_downstream", {})

    lines.extend(["", "## Cohort Flow (flowchart counts)"])
    lines.append(
        f"Box 1 - Raw posts + comments read: "
        f"{FLOW_COUNTS['raw_posts'] + FLOW_COUNTS['raw_comments']} "
        f"({FLOW_COUNTS['raw_posts']} posts, {FLOW_COUNTS['raw_comments']} comments)"
    )
    lines.append(
        f"Box 2 - After bot, deleted, and empty exclusion: "
        f"{FLOW_COUNTS['clean_posts'] + FLOW_COUNTS['clean_comments']}"
    )
    lines.append(
        f"Box 2 - After date and length filters: {FLOW_COUNTS['preprocessed']}"
    )
    lines.append(
        f"Box 3 - High/medium confidence contributions: {FLOW_COUNTS['eligible']}"
    )
    lines.append(f"Eligible authors per drug: {eligible_authors.to_dict()}")
    lines.append(f"Box 4 - Final analytic cohort: {len(df_patients)}")
    lines.append(
        f"Box 5 - Level A/B runs (final schema): "
        f"{fd.get('level_a_b_runs_final_schema', '')} | "
        f"patients with any completed switch: {fd.get('patients_any_switch', '')}"
    )
    lines.append(
        f"Box 6 - Level B side-effect switchers: "
        f"{fd.get('patients_side_effect_switch_level_b', '')} | "
        f"Level C verified: {fd.get('patients_level_c_verified', '')} "
        f"(deep-dive runs: {fd.get('deep_dive_runs', '')})"
    )
    lines.append(
        f"Box 7 - Validation: {fd.get('validation_per_task', '')} records per task "
        f"({fd.get('validation_outputs_reviewed', '')} outputs reviewed)"
    )
    lines.append(
        "Boxes 1-4 are computed live by the builder; Boxes 5-7 are taken from "
        "the analyser summary (summary_report.md) and must be updated there "
        "after any analyser re-run."
    )

    summary_path = out_dir / cfg["build_summary_output"]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# COMMAND-LINE ARGUMENTS
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build GLP-1 Reddit contribution and patient-level datasets."
    )

    parser.add_argument(
        "--output-dir",
        default=CONFIG["output_dir"],
        help="Directory for CSV and Markdown outputs.",
    )

    parser.add_argument(
        "--require-obesity-signal",
        action="store_true",
        help="Retain only high/medium-confidence contributions with obesity "
             "or weight-loss signals.",
    )

    parser.add_argument(
        "--hash-salt",
        default=os.getenv("GLP1_HASH_SALT", ""),
        help="Secret salt for pseudonymous user IDs. Prefer the "
             "GLP1_HASH_SALT environment variable.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cfg = dict(CONFIG)
    cfg["output_dir"] = args.output_dir
    cfg["require_obesity_signal"] = bool(args.require_obesity_signal)
    cfg["hash_salt"] = str(args.hash_salt).strip()

    if not cfg["hash_salt"]:
        raise ValueError(
            "Missing hash salt. Set GLP1_HASH_SALT before running, e.g.\n"
            'export GLP1_HASH_SALT="your-long-random-secret"'
        )

    out_dir = Path(cfg["output_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("GLP-1 Reddit Patient Record Builder")
    log.info("Builder version: %s", cfg["builder_version"])
    log.info("=" * 60)

    log.info("Loading posts and comments as separate author contributions...")
    df_contributions = load_contributions(cfg)

    if df_contributions.empty:
        log.warning(
            "No contributions loaded. Check CONFIG file paths and source files."
        )
        return

    contributions_path = out_dir / cfg["contributions_output"]
    df_contributions.to_csv(contributions_path, index=False, encoding="utf-8")

    log.info(
        "Contribution records saved: %s rows -> %s",
        len(df_contributions),
        contributions_path,
    )

    log.info("Building patient records with thread context...")
    df_patients = build_patient_records(df_contributions, cfg)

    if df_patients.empty:
        log.warning(
            "No patient records built. Try running without "
            "--require-obesity-signal or review the self-report filters."
        )
        return

    patients_path = out_dir / cfg["patients_output"]
    df_patients.to_csv(patients_path, index=False, encoding="utf-8")

    validation_df = make_validation_subset(df_patients, cfg)
    validation_path = out_dir / cfg["patient_validation_output"]
    validation_df.to_csv(validation_path, index=False, encoding="utf-8")

    write_summary(df_contributions, df_patients, out_dir, cfg)

    log.info("-" * 60)
    log.info("Patients built by source drug:")

    for source_drug, count in (
        df_patients["source_drug"].value_counts().sort_index().items()
    ):
        log.info("  %-15s %s", source_drug, count)

    log.info("-" * 60)
    log.info("Cohort flow (flowchart):")
    log.info(
        "  Raw: %s | Cleaned: %s | After filters: %s | Eligible: %s | Cohort: %s",
        FLOW_COUNTS["raw_posts"] + FLOW_COUNTS["raw_comments"],
        FLOW_COUNTS["clean_posts"] + FLOW_COUNTS["clean_comments"],
        FLOW_COUNTS["preprocessed"],
        FLOW_COUNTS["eligible"],
        len(df_patients),
    )
    log.info("-" * 60)
    log.info("Patient records -> %s", patients_path)
    log.info("Validation subset -> %s", validation_path)
    log.info("Build summary -> %s", out_dir / cfg["build_summary_output"])


if __name__ == "__main__":
    main()
