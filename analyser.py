"""
GLP-1 Reddit Analysis v4: Side Effects, Drug Switching, and Causal (Level C) Verification

Three GPT extraction tasks per eligible patient:
1. evidence_focused:
   - Side-effect extraction for RQ4, RQ5, and RQ6
2. switching_focused:
   - Completed GLP-1 medication switching and reasons only
     (supports multiple sequential switches per patient)
3. switch_reason_deep_dive (conditional, Level C):
   - Runs ONLY on patients with at least one completed switch attributed to
     side effects. Verifies whether the author EXPLICITLY connects named,
     personally-experienced side effects to the switch, with temporal order
     checked against the date stamps in the patient text.

Expected API calls:
    (patients x 2 base prompts) + (side-effect switchers x 1 deep dive)

Input:
    glp1_patient_build/glp1_reddit_patients.csv

Outputs:
    glp1_side_effect_switching_analysis/
        per_patient_gpt_results.csv
        per_patient_deep_dive_results.csv
        side_effect_frequency_by_drug.csv
        rq_effect_frequency_by_drug.csv
        rq_top3_effects_by_drug.csv
        drug_switching_frequency.csv
        causal_narratives.csv
        causal_effect_frequency_by_drug.csv
        manual_validation_subset.csv
        deep_dive_validation_subset.csv
        rq5_excluded_nonpsychiatric_effects.csv
        summary_report.md
        charts/
            rq4_gi_safety_top3_by_drug.png
            rq5_psychiatric_safety_top3_by_drug.png
            rq6_rare_other_safety_top3_by_drug.png
            causal_switching_motivating_effects_by_drug.png
            switching_sankey.html


"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from openai import OpenAI
from tqdm import tqdm


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

CONFIG: dict[str, Any] = {
    "input_file": "glp1_patient_build/glp1_reddit_patients.csv",
    "output_dir": "glp1_side_effect_switching_analysis",
    "model": "gpt-4.1-mini",
    "schema_version": "v4_efficacy_exclusion",
    "prompt_variants": [
        "evidence_focused",
        "switching_focused",
    ],
    "max_text_chars": 5000,
    "max_completion_tokens": 1000,
    "deep_dive_max_text_chars": 8000,
    "deep_dive_max_completion_tokens": 1200,
    "delay_seconds": 0.3,
    "max_retries": 3,
    "retry_backoff_seconds": 2.0,
    "checkpoint_every": 25,
    "top_n_effects": 3,
    "manual_validation_per_drug": 20,
    "random_seed": 42,
    "cost_input_per_1k_tokens": 0.00040,
    "cost_output_per_1k_tokens": 0.00160,
    "per_patient_output": "per_patient_gpt_results.csv",
    "deep_dive_output": "per_patient_deep_dive_results.csv",
    "frequency_output": "side_effect_frequency_by_drug.csv",
    "rq_frequency_output": "rq_effect_frequency_by_drug.csv",
    "top_effects_output": "rq_top3_effects_by_drug.csv",
    "switching_output": "drug_switching_frequency.csv",
    "causal_narratives_output": "causal_narratives.csv",
    "causal_frequency_output": "causal_effect_frequency_by_drug.csv",
    "validation_output": "manual_validation_subset.csv",
    "deep_dive_validation_output": "deep_dive_validation_subset.csv",
    "rq5_exclusions_output": "rq5_excluded_nonpsychiatric_effects.csv",
    "summary_output": "summary_report.md",
    "charts_dir": "charts",
}


# ---------------------------------------------------------------------
# DRUG DEFINITIONS
# ---------------------------------------------------------------------

DRUG_ORDER = [
    "liraglutide",
    "tirzepatide",
    "dulaglutide",
]

DRUG_DISPLAY_NAMES = {
    "liraglutide": "Liraglutide",
    "tirzepatide": "Tirzepatide",
    "dulaglutide": "Dulaglutide",
}

DRUG_COLOURS = {
    "Liraglutide": "#3B8FC2",
    "Tirzepatide": "#5A9A63",
    "Dulaglutide": "#D4942C",
}

DRUG_NORMALISATION = {
    "liraglutide": "liraglutide",
    "saxenda": "liraglutide",
    "victoza": "liraglutide",
    "tirzepatide": "tirzepatide",
    "mounjaro": "tirzepatide",
    "zepbound": "tirzepatide",
    "dulaglutide": "dulaglutide",
    "trulicity": "dulaglutide",
    "none": "none",
    "unknown": "none",
    "not mentioned": "none",
    "n/a": "none",
    "na": "none",
    "other_out_of_scope": "none",
    "": "none",
}


# ---------------------------------------------------------------------
# EFFECT NORMALISATION
# ---------------------------------------------------------------------

NOT_MENTIONED = {
    "",
    "none",
    "not mentioned",
    "not reported",
    "not stated",
    "unknown",
    "n/a",
    "na",
    "nan",
}

# v4: efficacy outcomes, not adverse events. Bare terms are dropped from
# all side-effect lists; modified terms (excessive/rapid/unintended weight
# loss) are produced by the synonym map and survive normalisation.
EFFICACY_NOT_ADVERSE = {
    "weight loss",
    "weight gain",
    "reduced appetite",
    "decreased appetite",
    "appetite suppression",
    "reduced cravings",
    "fewer cravings",
    "no cravings",
    "increased appetite",
    "improved a1c",
    "lower a1c",
    "improved glucose",
    "better blood sugar",
}

EFFECT_NORMALISATION = {
    "nauseous": "nausea",
    "vomit": "vomiting",
    "throwing up": "vomiting",
    "threw up": "vomiting",
    "diarrhoea": "diarrhea",
    "constipated": "constipation",
    "heartburn": "reflux/heartburn",
    "gerd": "reflux/heartburn",
    "acid reflux": "reflux/heartburn",
    "hair shedding": "hair loss",

    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhausted": "fatigue",
    "exhaustion": "fatigue",

    "anxious": "anxiety",
    "depressed": "depression",
    "depressed mood": "depression",
    "depressive symptoms": "depression",

    "panic attack": "panic",
    "panic attacks": "panic",
    "panic disorder": "panic",

    "sleep problems": "insomnia",
    "difficulty sleeping": "insomnia",
    "poor sleep": "insomnia",
    "sleeplessness": "insomnia",
    "sleep interruption": "sleep disturbance",

    "nightmare": "nightmares",
    "weird dreams": "vivid dreams",

    "self harm": "suicidal ideation/self harm",
    "self-harm": "suicidal ideation/self harm",
    "suicidal": "suicidal ideation/self harm",
    "suicide": "suicidal ideation/self harm",
    "suicidal thoughts": "suicidal ideation/self harm",

    "crying": "tearfulness",
    "crying spells": "tearfulness",

    "emotional lability": "mood changes",
    "mood issues": "mood changes",
    "emotional": "mood changes",

    "low motivation": "low motivation",
    "lack of motivation": "low motivation",
    "demotivation": "low motivation",

    "endless thoughts": "racing thoughts",
    "intense fear": "intense fear",

    "jitters": "jitteriness",

    "blurry vision": "vision changes",
    "blurred vision": "vision changes",

    # v4: problematic variants of therapeutic effects remain extractable.
    "lost too much weight": "excessive weight loss",
    "losing too much weight": "excessive weight loss",
    "weight loss too fast": "rapid weight loss",
    "losing weight too fast": "rapid weight loss",
    "unintentional weight loss": "unintended weight loss",
}


PSYCHIATRIC_SLEEP_EFFECTS = {
    "anxiety",
    "depression",
    "panic",

    "insomnia",
    "sleep disturbance",
    "excessive sleepiness",
    "nightmares",
    "vivid dreams",

    "irritability",
    "anger",
    "mood changes",
    "mood swings",
    "low mood",
    "tearfulness",

    "low motivation",
    "anhedonia",
    "intrusive thoughts",
    "racing thoughts",
    "intense fear",
    "depersonalization",
    "jitteriness",

    "suicidal ideation/self harm",
}

SIDE_EFFECT_KEYWORDS = [
    "nausea",
    "nauseous",
    "vomit",
    "vomiting",
    "throwing up",
    "constipation",
    "diarrhea",
    "diarrhoea",
    "reflux",
    "heartburn",
    "gerd",
    "bloating",
    "stomach pain",
    "abdominal pain",
    "cramp",
    "pancreatitis",
    "pancreas",
    "gastroparesis",
    "gallbladder",
    "gallstone",
    "anxiety",
    "depression",
    "panic",
    "suicidal",
    "self harm",
    "self-harm",
    "mood",
    "irritable",
    "insomnia",
    "fatigue",
    "tired",
    "exhausted",
    "hair loss",
    "hair shedding",
    "thyroid",
    "kidney",
    "renal",
    "vision",
    "blurry",
    "blurred",
    "rash",
    "hives",
    "allergic",
    "swelling",
    "side effect",
    "adverse",
]

# Anchors for the switching-focused window.
SWITCH_KEYWORDS = [
    "switched",
    "switching",
    "switch",
    "switched back",
    "stopped",
    "quit",
    "moved from",
    "went from",
    "changed to",
    "changed from",
    "now on",
    "now taking",
]


# ---------------------------------------------------------------------
# RESEARCH QUESTIONS
# ---------------------------------------------------------------------

RQ_DEFINITIONS = {
    "rq4_gi_safety": {
        "label": "RQ4: Gastrointestinal Safety",
        "input_column": "gi_side_effects",
        "title": "Top 3 Patient-Reported GI Side Effects by Drug",
        "filename": "rq4_gi_safety_top3_by_drug.png",
    },
    "rq5_psychiatric_safety": {
        "label": "RQ5: Psychiatric and Sleep Safety",
        "input_column": "psychiatric_side_effects",
        "title": "Top 3 Patient-Reported Psychiatric and Sleep Effects by Drug",
        "filename": "rq5_psychiatric_safety_top3_by_drug.png",
    },
    "rq6_rare_other_safety": {
        "label": "RQ6: Rare or Other Safety Signals",
        "input_column": "rare_or_other_side_effects",
        "title": "Top 3 Patient-Reported Rare or Other Safety Signals by Drug",
        "filename": "rq6_rare_other_safety_top3_by_drug.png",
    },
}

CAUSAL_DEFINITION = {
    "label": "Level C: Causal Switching",
    "input_column": "motivating_effects",
    "title": "Top Side Effects Explicitly Cited as Reasons for Completed Switching",
    "filename": "causal_switching_motivating_effects_by_drug.png",
}


# ---------------------------------------------------------------------
# PROMPTS
# ---------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "evidence_focused": """
You are a careful medical text reviewer extracting patient-reported side-effect
signals from Reddit text about GLP-1 medications.

Use only explicit statements made by the Reddit author in the supplied text.

Rules:
1. Extract a symptom only when the author clearly reports personally experiencing it.
2. Do not infer that a symptom was caused by medication.
3. These are patient-reported signals, not confirmed adverse drug reactions.
4. A symptom is extractable even if the author is uncertain whether it was
   caused by the medication, as long as they personally experienced it.
   Extract the symptom itself; do not extract or infer the causal claim.
   Example: "Not sure if this is perimenopause or a side effect, but my
   temperature regulation is off" -> extract "temperature dysregulation".
5. Do not extract general advice, warnings, quoted material, questions about
   whether something *could* happen in general, hypothetical possibilities,
   or another person's experience. (Note: a personally-experienced symptom
   the author is unsure was *caused by the drug* is still extractable per
   rule 4 -- this exclusion is about symptoms not experienced at all, not
   about causal uncertainty.)
6. Use concise standardised clinical terms of one to three words only.
7. Put gastrointestinal effects only in gi_side_effects.
8. Put psychiatric and sleep effects only in psychiatric_side_effects.
9. Put all other possible effects only in rare_or_other_side_effects.
10. Fatigue, tiredness, and weakness are not psychiatric effects. Put them in
    rare_or_other_side_effects if personally reported.
11. Side effects include lab/biomarker changes explicitly self-reported,
    motor or sensory changes (e.g., numbness, weakness in a limb), menstrual
    or hormonal changes (e.g., missed period), and appearance changes
    (e.g., hair texture change), in addition to typical GI, psychiatric, and
    physical symptoms. Route these to rare_or_other_side_effects unless they
    are clearly GI or psychiatric/sleep in nature. However, lab/biomarker
    changes count only when framed as abnormal or concerning (e.g., "liver
    enzymes elevated", "blood sugar dropped too low"), not when described as
    improvements (e.g., "A1C went down", "glucose improved").
12. A medication switch requires an explicit completed first-person statement,
    for example: "I switched from Saxenda to Mounjaro."
13. Do not count considering, asking about, comparing, or planning a switch.
14. Evidence quote must be short, verbatim, and directly support an extracted
    side effect.
15. If no extractable signal exists, return empty lists and an empty quote.
16. Return only JSON matching the supplied schema.
17. Intended therapeutic effects are NOT side effects. Do not extract weight
    loss, reduced appetite, fewer cravings, or improved glucose/A1C as side
    effects; these are efficacy outcomes.
18. Exception to rule 17: if the author explicitly frames such an effect as
    unwanted, excessive, or harmful ("lost weight too fast", "keep losing
    weight past my goal", "blood sugar dropped too low"), extract it with a
    modified term such as "excessive weight loss", "rapid weight loss",
    "unintended weight loss", or "hypoglycemia".
19. Weight gain, or no weight loss, on a weight-loss medication is efficacy
    failure, not a side effect. Do not extract it as a side effect. (It is
    captured under switching reasons as ineffective_plateau.)
""",

    "switching_focused": """
You are a careful medical text reviewer identifying completed medication
switches described by the Reddit author, involving Mounjaro/Zepbound
(tirzepatide), Saxenda/Victoza (liraglutide), and/or Trulicity (dulaglutide).

Your task is medication-switch extraction only. Do not extract side effects
unless they are needed to identify the reason for a completed switch.

Definitions:
- A completed switch occurs when the author personally states they stopped,
  changed, moved, went from, changed from, switched back to, got switched to,
  was switched to, or are now taking one medication after another medication.
  Passive constructions count (e.g., "I got switched to X by my doctor").
  Returning to a previously used drug also counts as a completed switch
  (e.g., "switched back to Mounjaro" after having been on it before).
- A planned, considered, suggested, requested, or hypothetical switch is not
  a completed switch.
- Do not infer a switch from a medication comparison or because two medicines
  are mentioned in the same post.

Drug scope and mappings:
- Mounjaro or Zepbound = tirzepatide
- Saxenda or Victoza = liraglutide
- Trulicity = dulaglutide
- This project only tracks the three drugs above. If the author mentions a
  switch to or from a drug outside this scope (e.g., semaglutide products
  such as Wegovy, Ozempic, or Rybelsus), do not attempt to map that drug.
  - If the entire switch is between out-of-scope drugs, do not record it;
    set switch_occurred to false and return an empty switches array.
  - If one side of a switch is in-scope and the other is out-of-scope
    (e.g., Trulicity -> Ozempic), record the entry with the in-scope drug
    named normally and the out-of-scope side labeled "other_out_of_scope".

Rules:
1. Use only statements about the Reddit author's own treatment history.
2. Extract every completed switch as a separate entry in the switches array,
   in chronological order if determinable. A patient may report multiple
   sequential switches (e.g., Drug A -> Drug B -> Drug A again). Each hop
   is its own entry with its own switch_from, switch_to, reason, and quote.
3. Each entry must have a direction: switch_from and switch_to.
4. If the author stopped a drug without starting another drug (in-scope or
   out-of-scope), do not record it as a switch; note it only if it is needed
   as context for a later switch.
5. If timing is unclear but a completed change is clearly described, record it.
6. For each entry, record one primary switch_reason_category:
   side_effects, cost_insurance, ineffective_plateau,
   shortage_availability, doctor_recommendation, other, or none.
7. Use side_effects only when the author explicitly connects the completed
   switch to an unwanted symptom, intolerance, or adverse experience.
8. Supply a short verbatim evidence quote for each entry, explicitly
   supporting that specific completed switch.
9. If no completed switch exists, set switch_occurred to false and return an
   empty switches array.
10. Always return empty arrays for gi_side_effects, psychiatric_side_effects,
    and rare_or_other_side_effects.
11. Return only JSON matching the supplied schema.
""",

    "switch_reason_deep_dive": """
You are a careful medical text reviewer verifying causal links between
personally-experienced side effects and completed medication switches in
Reddit text about GLP-1 medications.

You are given:
- The patient's date-stamped Reddit contributions in chronological order.
- Previously identified completed switch(es) attributed to side effects.

Your task: determine whether the author EXPLICITLY connects one or more
personally-experienced side effects to each completed switch.

Rules:
1. A motivating effect must be a symptom the author personally experienced
   AND explicitly cites as a reason for stopping or switching medication.
2. Explicit causal language includes: "I switched because of the nausea",
   "the vomiting made me quit", "I couldn't continue due to...",
   "my doctor switched me after I reported...".
3. Do NOT count:
   - side effects mentioned without any link to the switch;
   - switches attributed only to cost, shortage, or ineffectiveness;
   - complaints that begin after the switch and do not explain it.
4. Temporal order: a motivating effect must be described as occurring BEFORE
   the switch. Use the date stamps ([POST 2023-04-11] etc.) to check order;
   set temporal_order_confirmed only when the dates support it.
5. Use concise standardised clinical terms of one to three words for
   motivating effects (e.g. nausea, vomiting, gastroparesis, anxiety,
   depression, insomnia, fatigue, hair loss).
6. Record severity signals ("unbearable", "severe", "hospitalised") and
   persistence signals ("every day for months", "kept happening") as short
   verbatim strings.
7. If the switch is attributed to side effects in general but no specific
   effect is named, return an empty causal_switches array.
8. Intended therapeutic effects (weight loss, reduced appetite, improved
   glucose) are not side effects and must not be used as motivating effects.
   Weight gain or plateau is efficacy failure, captured by the switch reason
   category, not as a motivating effect.
9. Return only JSON matching the supplied schema.
""",
}

USER_PROMPT_TEMPLATE = """
Patient metadata:
Patient ID: {patient_id}
Source-drug cohort: {drug}
Indication label: {indication}

Patient-authored Reddit contributions:
{text}

Return the requested structured extraction.
Do not diagnose the patient.
Do not claim causality.
"""

DEEP_DIVE_USER_TEMPLATE = """
Patient metadata:
Patient ID: {patient_id}
Source-drug cohort: {drug}

Previously identified completed switch(es) attributed to side effects:
{switches_json}

Patient-authored Reddit contributions (chronological, date-stamped):
{text}

Verify the causal link between personally-experienced side effects and the
switch(es). Do not diagnose. Do not infer causality beyond explicit statements.
"""


# ---------------------------------------------------------------------
# STRUCTURED OUTPUT SCHEMAS
# ---------------------------------------------------------------------

ANALYSIS_SCHEMA = {
    "name": "glp1_reddit_extraction",
    "schema": {
        "type": "object",
        "properties": {
            "has_side_effect_evidence": {
                "type": "boolean",
            },
            "gi_side_effects": {
                "type": "array",
                "items": {"type": "string"},
            },
            "psychiatric_side_effects": {
                "type": "array",
                "items": {"type": "string"},
            },
            "rare_or_other_side_effects": {
                "type": "array",
                "items": {"type": "string"},
            },
            "side_effect_confidence": {
                "type": "string",
                "enum": ["none", "speculative", "confirmed"],
            },
            "switch_occurred": {
                "type": "boolean",
            },
            "switches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "switch_from": {
                            "type": "string",
                        },
                        "switch_to": {
                            "type": "string",
                        },
                        "switch_reason_category": {
                            "type": "string",
                            "enum": [
                                "side_effects",
                                "cost_insurance",
                                "ineffective_plateau",
                                "shortage_availability",
                                "doctor_recommendation",
                                "other",
                                "none",
                            ],
                        },
                        "switch_reason_detail": {
                            "type": "string",
                        },
                        "evidence_quote": {
                            "type": "string",
                        },
                    },
                    "required": [
                        "switch_from",
                        "switch_to",
                        "switch_reason_category",
                        "switch_reason_detail",
                        "evidence_quote",
                    ],
                    "additionalProperties": False,
                },
            },
            "evidence_quote": {
                "type": "string",
            },
            "confidence": {
                "type": "string",
                "enum": ["low", "medium", "high"],
            },
            "notes": {
                "type": "string",
            },
        },
        "required": [
            "has_side_effect_evidence",
            "gi_side_effects",
            "psychiatric_side_effects",
            "rare_or_other_side_effects",
            "side_effect_confidence",
            "switch_occurred",
            "switches",
            "evidence_quote",
            "confidence",
            "notes",
        ],
        "additionalProperties": False,
    },
    "strict": True,
}

DEEP_DIVE_SCHEMA = {
    "name": "glp1_causal_switch_verification",
    "schema": {
        "type": "object",
        "properties": {
            "causal_switches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "switch_from": {"type": "string"},
                        "switch_to": {"type": "string"},
                        "motivating_effects": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "explicit_causal_statement": {"type": "boolean"},
                        "temporal_order_confirmed": {"type": "boolean"},
                        "severity_signals": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "persistence_signals": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "evidence_quote": {"type": "string"},
                    },
                    "required": [
                        "switch_from",
                        "switch_to",
                        "motivating_effects",
                        "explicit_causal_statement",
                        "temporal_order_confirmed",
                        "severity_signals",
                        "persistence_signals",
                        "evidence_quote",
                    ],
                    "additionalProperties": False,
                },
            },
            "confidence": {
                "type": "string",
                "enum": ["low", "medium", "high"],
            },
            "notes": {
                "type": "string",
            },
        },
        "required": ["causal_switches", "confidence", "notes"],
        "additionalProperties": False,
    },
    "strict": True,
}


# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def get_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if api_key:
        return api_key

    return getpass.getpass(
        "Paste your OpenAI API key and press Enter: "
    ).strip()


def normalise_drug(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return DRUG_NORMALISATION.get(text, text)


def normalise_effect(value: Any) -> str:
    """Normalise an effect term; return "" for noise or efficacy outcomes.

    v4: the synonym map is applied BEFORE the exclusion sets so that
    modified therapeutic terms (e.g. "excessive weight loss") survive
    while bare efficacy terms (e.g. "weight loss") are dropped.
    """
    text = str(value or "").strip().lower()
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)

    text = EFFECT_NORMALISATION.get(text, text)

    if text in NOT_MENTIONED or text in EFFICACY_NOT_ADVERSE:
        return ""

    return text


def clean_effect_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    effects = []

    for item in value:
        effect = normalise_effect(item)

        if effect:
            effects.append(effect)

    return sorted(set(effects))


def split_effects(value: Any) -> list[str]:
    effects = []

    for item in str(value or "").split(";"):
        effect = normalise_effect(item)

        if effect:
            effects.append(effect)

    return sorted(set(effects))


def find_patient_id_column(df: pd.DataFrame) -> str:
    possible_columns = [
        "cohort_patient_id",
        "patient_id",
        "global_patient_id",
    ]

    for column in possible_columns:
        if column in df.columns:
            return column

    raise ValueError(
        "Input CSV needs cohort_patient_id, patient_id, or global_patient_id."
    )


def find_drug_column(df: pd.DataFrame) -> str:
    possible_columns = [
        "source_drug",
        "drug",
    ]

    for column in possible_columns:
        if column in df.columns:
            return column

    raise ValueError(
        "Input CSV needs source_drug or drug."
    )


def get_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)

    if not usage:
        return 0, 0, 0

    prompt_tokens = int(
        getattr(usage, "prompt_tokens", 0) or 0
    )

    completion_tokens = int(
        getattr(usage, "completion_tokens", 0) or 0
    )

    total_tokens = int(
        getattr(
            usage,
            "total_tokens",
            prompt_tokens + completion_tokens,
        ) or 0
    )

    return prompt_tokens, completion_tokens, total_tokens


def parse_switches_json(value: Any) -> list[dict[str, Any]]:
    """Safely parse a switches JSON column back into a list of dicts."""
    if isinstance(value, list):
        return value

    text = str(value or "").strip()

    if not text or text.lower() == "nan":
        return []

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []

    if isinstance(parsed, list):
        return parsed

    return []


# ---------------------------------------------------------------------
# TEXT WINDOWS (variant-aware keyword anchoring)
# ---------------------------------------------------------------------

def keyword_anchored_window(
    text: Any,
    max_chars: int,
    keywords: list[str],
) -> str:
    text = str(text or "")

    if len(text) <= max_chars:
        return text

    lower_text = text.lower()
    keyword_positions: list[int] = []

    for keyword in keywords:
        position = lower_text.find(keyword)

        while position >= 0:
            keyword_positions.append(position)
            position = lower_text.find(
                keyword,
                position + len(keyword),
            )

    keyword_positions = sorted(set(keyword_positions))[:6]

    if not keyword_positions:
        first_length = max_chars // 2
        final_length = max_chars - first_length

        return (
            text[:first_length].rstrip()
            + "\n\n[... middle omitted ...]\n\n"
            + text[-final_length:].lstrip()
        )

    window_size = max(
        500,
        int(max_chars * 0.70 / len(keyword_positions)),
    )

    windows: list[tuple[int, int]] = []

    for position in keyword_positions:
        start = max(0, position - window_size // 2)
        end = min(len(text), position + window_size // 2)
        windows.append((start, end))

    merged_windows: list[tuple[int, int]] = []

    for start, end in windows:
        if not merged_windows or start > merged_windows[-1][1]:
            merged_windows.append((start, end))
        else:
            merged_windows[-1] = (
                merged_windows[-1][0],
                max(merged_windows[-1][1], end),
            )

    snippets = [
        text[start:end].strip()
        for start, end in merged_windows
    ]

    snippet_text = "\n\n---\n\n".join(snippets)

    anchor_budget = max(
        800,
        max_chars - len(snippet_text),
    )

    first_anchor = text[:anchor_budget // 2].rstrip()
    final_anchor = text[-(anchor_budget // 2):].lstrip()

    selected = (
        first_anchor
        + "\n\n[... keyword-related context ...]\n\n"
        + snippet_text
        + "\n\n[... final context ...]\n\n"
        + final_anchor
    )

    return selected[:max_chars]


def side_effect_focused_window(text: Any, max_chars: int) -> str:
    return keyword_anchored_window(text, max_chars, SIDE_EFFECT_KEYWORDS)


def switching_focused_window(text: Any, max_chars: int) -> str:
    return keyword_anchored_window(text, max_chars, SWITCH_KEYWORDS)


def causal_focused_window(text: Any, max_chars: int) -> str:
    return keyword_anchored_window(
        text,
        max_chars,
        SIDE_EFFECT_KEYWORDS + SWITCH_KEYWORDS,
    )


# ---------------------------------------------------------------------
# GPT API EXTRACTION: BASE TASKS
# ---------------------------------------------------------------------

def extract_patient(
    row: pd.Series,
    client: OpenAI,
    cfg: dict[str, Any],
    prompt_variant: str,
) -> dict[str, Any]:
    patient_id = str(row["patient_id"])
    drug = str(row["drug"])

    if prompt_variant == "switching_focused":
        text = switching_focused_window(
            row.get("patient_text", ""), int(cfg["max_text_chars"]),
        )
    else:
        text = side_effect_focused_window(
            row.get("patient_text", ""), int(cfg["max_text_chars"]),
        )

    user_prompt = USER_PROMPT_TEMPLATE.format(
        patient_id=patient_id,
        drug=drug,
        indication=row.get("primary_indication_label", ""),
        text=text,
    )

    result: dict[str, Any] = {
        "patient_id": patient_id,
        "drug": drug,
        "model": cfg["model"],
        "schema_version": cfg["schema_version"],
        "prompt_variant": prompt_variant,
        "primary_indication_label": row.get(
            "primary_indication_label", "",
        ),
        "contribution_count": row.get("contribution_count", 0),
        "total_word_count": row.get("total_word_count", 0),
        "has_side_effect_evidence": False,
        "gi_side_effects": "",
        "psychiatric_side_effects": "",
        "rare_or_other_side_effects": "",
        "all_side_effects": "",
        "side_effect_confidence": "none",
        "switch_occurred": False,
        "switches_json": "[]",
        "evidence_quote": "",
        "confidence": "low",
        "notes": "",
        "status": "api_error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    request_kwargs = {
        "model": cfg["model"],
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPTS[prompt_variant],
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0,
        "max_completion_tokens": int(cfg["max_completion_tokens"]),
        "response_format": {
            "type": "json_schema",
            "json_schema": ANALYSIS_SCHEMA,
        },
    }

    total_attempts = int(cfg["max_retries"]) + 1

    for attempt in range(1, total_attempts + 1):
        try:
            response = client.chat.completions.create(
                **request_kwargs
            )

            content = (
                response.choices[0].message.content or ""
            )

            parsed = json.loads(content)

            gi_effects = clean_effect_list(
                parsed.get("gi_side_effects", [])
            )

            psychiatric_effects = clean_effect_list(
                parsed.get("psychiatric_side_effects", [])
            )

            rare_other_effects = clean_effect_list(
                parsed.get("rare_or_other_side_effects", [])
            )

            all_effects = sorted(
                set(
                    gi_effects
                    + psychiatric_effects
                    + rare_other_effects
                )
            )

            switch_occurred_raw = bool(
                parsed.get("switch_occurred", False)
            )

            raw_switches = parsed.get("switches", [])
            valid_switches: list[dict[str, str]] = []

            if isinstance(raw_switches, list):
                for entry in raw_switches:
                    if not isinstance(entry, dict):
                        continue

                    switch_from = normalise_drug(
                        entry.get("switch_from", "none")
                    )
                    switch_to = normalise_drug(
                        entry.get("switch_to", "none")
                    )

                    # Only keep switches where both sides are tracked
                    # drugs and they differ. Out-of-scope entries
                    # (e.g. semaglutide products) are dropped here.
                    if (
                        switch_from in DRUG_ORDER
                        and switch_to in DRUG_ORDER
                        and switch_from != switch_to
                    ):
                        valid_switches.append(
                            {
                                "switch_from": switch_from,
                                "switch_to": switch_to,
                                "switch_reason_category": str(
                                    entry.get(
                                        "switch_reason_category", "none",
                                    )
                                ).strip(),
                                "switch_reason_detail": str(
                                    entry.get("switch_reason_detail", "")
                                ).strip(),
                                "evidence_quote": str(
                                    entry.get("evidence_quote", "")
                                ).strip(),
                            }
                        )

            switch_occurred = (
                switch_occurred_raw and bool(valid_switches)
            )

            prompt_tokens, completion_tokens, total_tokens = (
                get_usage(response)
            )

            result.update(
                {
                    "has_side_effect_evidence": bool(
                        parsed.get("has_side_effect_evidence", False)
                    ) and bool(all_effects),
                    "gi_side_effects": "; ".join(gi_effects),
                    "psychiatric_side_effects": "; ".join(
                        psychiatric_effects
                    ),
                    "rare_or_other_side_effects": "; ".join(
                        rare_other_effects
                    ),
                    "all_side_effects": "; ".join(all_effects),
                    "side_effect_confidence": str(
                        parsed.get("side_effect_confidence", "none")
                    ).strip().lower(),
                    "switch_occurred": switch_occurred,
                    "switches_json": json.dumps(valid_switches),
                    "evidence_quote": str(
                        parsed.get("evidence_quote", "")
                    ).strip(),
                    "confidence": str(
                        parsed.get("confidence", "low")
                    ).strip().lower(),
                    "notes": str(parsed.get("notes", "")).strip(),
                    "status": "ok",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                }
            )

            return result

        except Exception as error:
            result["status"] = "api_error"
            result["notes"] = str(error)[:500]

            if attempt < total_attempts:
                wait_time = (
                    float(cfg["retry_backoff_seconds"])
                    * (2 ** (attempt - 1))
                )

                log.warning(
                    "Retrying patient=%s prompt=%s in %.1f seconds",
                    patient_id,
                    prompt_variant,
                    wait_time,
                )

                time.sleep(wait_time)

    return result


# ---------------------------------------------------------------------
# GPT API EXTRACTION: LEVEL C DEEP DIVE
# ---------------------------------------------------------------------

def extract_deep_dive(
    row: pd.Series,
    switch_entries: list[dict[str, Any]],
    client: OpenAI,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    patient_id = str(row["patient_id"])

    text = causal_focused_window(
        row.get("patient_text", ""),
        int(cfg["deep_dive_max_text_chars"]),
    )

    user_prompt = DEEP_DIVE_USER_TEMPLATE.format(
        patient_id=patient_id,
        drug=str(row["drug"]),
        switches_json=json.dumps(switch_entries, indent=2),
        text=text,
    )

    result: dict[str, Any] = {
        "patient_id": patient_id,
        "drug": str(row["drug"]),
        "model": cfg["model"],
        "schema_version": cfg["schema_version"],
        "prompt_variant": "switch_reason_deep_dive",
        "side_effect_switch_count": len(switch_entries),
        "causal_switch_identified": False,
        "causal_switches_json": "[]",
        "confidence": "low",
        "notes": "",
        "status": "api_error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    request_kwargs = {
        "model": cfg["model"],
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPTS["switch_reason_deep_dive"],
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0,
        "max_completion_tokens": int(
            cfg["deep_dive_max_completion_tokens"]
        ),
        "response_format": {
            "type": "json_schema",
            "json_schema": DEEP_DIVE_SCHEMA,
        },
    }

    total_attempts = int(cfg["max_retries"]) + 1

    for attempt in range(1, total_attempts + 1):
        try:
            response = client.chat.completions.create(**request_kwargs)
            parsed = json.loads(
                response.choices[0].message.content or ""
            )

            causal_entries: list[dict[str, Any]] = []

            for entry in parsed.get("causal_switches", []):
                if not isinstance(entry, dict):
                    continue

                switch_from = normalise_drug(
                    entry.get("switch_from", "none")
                )
                switch_to = normalise_drug(
                    entry.get("switch_to", "none")
                )

                if (
                    switch_from not in DRUG_ORDER
                    or switch_to not in DRUG_ORDER
                    or switch_from == switch_to
                ):
                    continue

                causal_entries.append(
                    {
                        "switch_from": switch_from,
                        "switch_to": switch_to,
                        "motivating_effects": clean_effect_list(
                            entry.get("motivating_effects", [])
                        ),
                        "explicit_causal_statement": bool(
                            entry.get("explicit_causal_statement", False)
                        ),
                        "temporal_order_confirmed": bool(
                            entry.get("temporal_order_confirmed", False)
                        ),
                        "severity_signals": [
                            str(s).strip()
                            for s in entry.get("severity_signals", [])
                            if str(s).strip()
                        ],
                        "persistence_signals": [
                            str(s).strip()
                            for s in entry.get("persistence_signals", [])
                            if str(s).strip()
                        ],
                        "evidence_quote": str(
                            entry.get("evidence_quote", "")
                        ).strip(),
                    }
                )

            prompt_tokens, completion_tokens, total_tokens = (
                get_usage(response)
            )

            result.update(
                {
                    "causal_switch_identified": bool(causal_entries),
                    "causal_switches_json": json.dumps(causal_entries),
                    "confidence": str(
                        parsed.get("confidence", "low")
                    ).strip().lower(),
                    "notes": str(parsed.get("notes", "")).strip(),
                    "status": "ok",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                }
            )

            return result

        except Exception as error:
            result["status"] = "api_error"
            result["notes"] = str(error)[:500]

            if attempt < total_attempts:
                wait_time = (
                    float(cfg["retry_backoff_seconds"])
                    * (2 ** (attempt - 1))
                )

                log.warning(
                    "Retrying deep dive patient=%s in %.1f seconds",
                    patient_id,
                    wait_time,
                )

                time.sleep(wait_time)

    return result


# ---------------------------------------------------------------------
# RESUME SUPPORT (model-aware keys, multi-model safe)
# ---------------------------------------------------------------------

def load_existing_results(
    results_path: Path,
    cfg: dict[str, Any],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load prior rows keyed by (model, patient_id, prompt_variant).

    Rows from other models are kept in the map so save_result_map never
    deletes them. Stale-schema rows are kept on disk but never reused.
    """
    if not results_path.exists():
        return {}

    df_existing = pd.read_csv(results_path, encoding="utf-8")

    required_columns = {
        "patient_id",
        "prompt_variant",
        "model",
        "status",
    }

    if df_existing.empty:
        return {}

    if not required_columns.issubset(df_existing.columns):
        log.warning(
            "Existing result CSV does not have the expected columns. "
            "Resume data will not be used."
        )
        return {}

    if "schema_version" not in df_existing.columns:
        log.warning(
            "Existing result CSV has no schema_version column "
            "(old-format file). Rows will be treated as stale."
        )

    results: dict[tuple[str, str, str], dict[str, Any]] = {}

    for _, row in df_existing.iterrows():
        key = (
            str(row["model"]),
            str(row["patient_id"]),
            str(row["prompt_variant"]),
        )
        results[key] = row.to_dict()

    return results


def is_row_reusable(
    row: dict[str, Any],
    cfg: dict[str, Any],
) -> bool:
    return (
        str(row.get("schema_version", "")) == str(cfg["schema_version"])
        and str(row.get("status", "")) == "ok"
    )


def save_result_map(
    result_map: dict[tuple[str, str, str], dict[str, Any]],
    results_path: Path,
) -> pd.DataFrame:
    df_results = pd.DataFrame(list(result_map.values()))

    if not df_results.empty:
        df_results = df_results.sort_values(
            ["model", "prompt_variant", "drug", "patient_id"]
        ).reset_index(drop=True)

    df_results.to_csv(results_path, index=False, encoding="utf-8")

    return df_results


def run_gpt_analysis(
    df_input: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    results_path = out_dir / cfg["per_patient_output"]

    result_map = load_existing_results(results_path, cfg)
    model = str(cfg["model"])

    all_runs = [
        (str(row["patient_id"]), prompt_variant)
        for _, row in df_input.iterrows()
        for prompt_variant in cfg["prompt_variants"]
    ]

    outstanding_runs = []

    for patient_id, prompt_variant in all_runs:
        existing = result_map.get((model, patient_id, prompt_variant))

        if existing is None or not is_row_reusable(existing, cfg):
            outstanding_runs.append((patient_id, prompt_variant))

    completed = len(all_runs) - len(outstanding_runs)

    log.info("Total planned base API calls: %s", len(all_runs))
    log.info("Already successful: %s", completed)
    log.info("Remaining base calls: %s", len(outstanding_runs))

    if not outstanding_runs:
        return save_result_map(result_map, results_path)

    api_key = get_api_key()

    if not api_key:
        raise ValueError("No OpenAI API key was provided.")

    client = OpenAI(api_key=api_key)

    patient_lookup = df_input.set_index("patient_id", drop=False)

    since_save = 0

    for patient_id, prompt_variant in tqdm(
        outstanding_runs,
        total=len(outstanding_runs),
        desc="Running GPT extraction",
    ):
        row = patient_lookup.loc[patient_id]

        result = extract_patient(
            row=row,
            client=client,
            cfg=cfg,
            prompt_variant=prompt_variant,
        )

        result_map[(model, patient_id, prompt_variant)] = result

        since_save += 1

        if since_save >= int(cfg["checkpoint_every"]):
            save_result_map(result_map, results_path)
            since_save = 0

        time.sleep(float(cfg["delay_seconds"]))

    return save_result_map(result_map, results_path)


def explode_side_effect_switches(
    df_results: pd.DataFrame,
) -> pd.DataFrame:
    """One row per (patient, switch) where reason == side_effects."""
    successful = df_results[
        (df_results["status"].astype(str) == "ok")
        & (
            df_results["prompt_variant"].astype(str)
            == "switching_focused"
        )
        & (df_results["switch_occurred"] == True)  # noqa: E712
    ]

    rows = []

    for _, row in successful.iterrows():
        for entry in parse_switches_json(row.get("switches_json", "[]")):
            if (
                str(entry.get("switch_reason_category", "")).strip()
                != "side_effects"
            ):
                continue

            switch_from = normalise_drug(entry.get("switch_from", "none"))

            if switch_from not in DRUG_ORDER:
                continue

            rows.append(
                {
                    "patient_id": str(row["patient_id"]),
                    "switch_from": switch_from,
                    "switch_to": normalise_drug(
                        entry.get("switch_to", "none")
                    ),
                    "switch_reason_detail": str(
                        entry.get("switch_reason_detail", "")
                    ),
                }
            )

    return pd.DataFrame(rows)


def run_deep_dive_analysis(
    df_input: pd.DataFrame,
    df_results: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Stage 3: verify causal side-effect -> switch links (conditional)."""
    results_path = out_dir / cfg["deep_dive_output"]

    result_map = load_existing_results(results_path, cfg)
    model = str(cfg["model"])

    df_se_switches = explode_side_effect_switches(df_results)

    if df_se_switches.empty:
        log.warning(
            "No side-effect-attributed switches found; skipping deep dive."
        )
        return save_result_map(result_map, results_path)

    switchers = (
        df_se_switches.groupby("patient_id")
        .apply(lambda g: g.to_dict("records"), include_groups=False)
        .to_dict()
    )

    outstanding = [
        pid
        for pid in switchers
        if not is_row_reusable(
            result_map.get((model, pid, "switch_reason_deep_dive"), {}),
            cfg,
        )
    ]

    log.info("Side-effect switchers eligible for deep dive: %s", len(switchers))
    log.info("Deep-dive calls remaining: %s", len(outstanding))

    if not outstanding:
        return save_result_map(result_map, results_path)

    api_key = get_api_key()

    if not api_key:
        raise ValueError("No OpenAI API key was provided.")

    client = OpenAI(api_key=api_key)

    lookup = df_input.set_index("patient_id", drop=False)

    since_save = 0

    for patient_id in tqdm(outstanding, desc="Running causal deep-dive"):
        if patient_id not in lookup.index:
            continue

        result = extract_deep_dive(
            lookup.loc[patient_id],
            switchers[patient_id],
            client,
            cfg,
        )

        result_map[(model, patient_id, "switch_reason_deep_dive")] = result

        since_save += 1

        if since_save >= int(cfg["checkpoint_every"]):
            save_result_map(result_map, results_path)
            since_save = 0

        time.sleep(float(cfg["delay_seconds"]))

    return save_result_map(result_map, results_path)


# ---------------------------------------------------------------------
# SIDE-EFFECT FREQUENCY TABLES
# ---------------------------------------------------------------------

def build_frequency_table(
    df_results: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    successful = df_results[
        (df_results["status"].astype(str) == "ok")
        & (
            df_results["prompt_variant"].astype(str)
            == "evidence_focused"
        )
    ].copy()

    denominators = (
        successful.groupby("drug")["patient_id"]
        .nunique()
        .reset_index(name="patients_analyzed")
    )

    for _, row in successful.iterrows():
        for effect in split_effects(row.get("all_side_effects", "")):
            rows.append(
                {
                    "drug": row["drug"],
                    "patient_id": row["patient_id"],
                    "side_effect": effect,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "drug",
                "side_effect",
                "patient_mentions",
                "patients_analyzed",
                "pct_patients",
            ]
        )

    df_frequency = (
        pd.DataFrame(rows)
        .groupby(["drug", "side_effect"])
        .agg(patient_mentions=("patient_id", "nunique"))
        .reset_index()
        .merge(denominators, on="drug", how="left")
    )

    df_frequency["pct_patients"] = (
        df_frequency["patient_mentions"]
        / df_frequency["patients_analyzed"]
        * 100
    ).round(1)

    return df_frequency.sort_values(
        ["drug", "patient_mentions", "side_effect"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def build_rq_mentions(
    df_results: pd.DataFrame,
    rq_key: str,
    rq_definition: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    successful = df_results[
        (df_results["status"].astype(str) == "ok")
        & (
            df_results["prompt_variant"].astype(str)
            == "evidence_focused"
        )
    ].copy()

    effect_column = rq_definition["input_column"]

    for _, row in successful.iterrows():
        effects = split_effects(row.get(effect_column, ""))

        for effect in effects:
            if (
                rq_key == "rq5_psychiatric_safety"
                and effect not in PSYCHIATRIC_SLEEP_EFFECTS
            ):
                exclusions.append(
                    {
                        "patient_id": row["patient_id"],
                        "drug": row["drug"],
                        "excluded_effect": effect,
                        "reason": (
                            "Not in predefined psychiatric or sleep "
                            "effect dictionary"
                        ),
                    }
                )
                continue

            rows.append(
                {
                    "research_question": rq_key,
                    "rq_label": rq_definition["label"],
                    "patient_id": row["patient_id"],
                    "drug": row["drug"],
                    "effect": effect,
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(exclusions)


def build_rq_frequency(
    df_mentions: pd.DataFrame,
    df_results: pd.DataFrame,
) -> pd.DataFrame:
    if df_mentions.empty:
        return pd.DataFrame()

    successful = df_results[
        (df_results["status"].astype(str) == "ok")
        & (
            df_results["prompt_variant"].astype(str)
            == "evidence_focused"
        )
    ].copy()

    denominators = (
        successful.groupby("drug")["patient_id"]
        .nunique()
        .reset_index(name="patients_analyzed")
    )

    df_frequency = (
        df_mentions.groupby(
            ["research_question", "rq_label", "drug", "effect"]
        )
        .agg(patient_mentions=("patient_id", "nunique"))
        .reset_index()
        .merge(denominators, on="drug", how="left")
    )

    df_frequency["pct_patients"] = (
        df_frequency["patient_mentions"]
        / df_frequency["patients_analyzed"]
        * 100
    ).round(1)

    return df_frequency.sort_values(
        ["research_question", "patient_mentions", "effect", "drug"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# RQ4, RQ5, RQ6 CHARTS
# ---------------------------------------------------------------------

def select_top_effects(
    df_rq_frequency: pd.DataFrame,
    rq_key: str,
    top_n: int,
) -> list[str]:
    subset = df_rq_frequency[
        df_rq_frequency["research_question"] == rq_key
    ].copy()

    if subset.empty:
        return []

    totals = (
        subset.groupby("effect")
        .agg(total_patient_mentions=("patient_mentions", "sum"))
        .reset_index()
        .sort_values(
            ["total_patient_mentions", "effect"],
            ascending=[False, True],
        )
    )

    return totals.head(top_n)["effect"].tolist()


def create_chart_data(
    df_rq_frequency: pd.DataFrame,
    rq_key: str,
    top_effects: list[str],
) -> pd.DataFrame:
    subset = df_rq_frequency[
        (df_rq_frequency["research_question"] == rq_key)
        & (df_rq_frequency["effect"].isin(top_effects))
    ].copy()

    full_index = pd.MultiIndex.from_product(
        [top_effects, DRUG_ORDER],
        names=["effect", "drug"],
    )

    chart_data = (
        subset.set_index(["effect", "drug"])
        .reindex(full_index)
        .reset_index()
    )

    chart_data["patient_mentions"] = (
        chart_data["patient_mentions"].fillna(0).astype(int)
    )

    chart_data["drug_label"] = chart_data["drug"].map(DRUG_DISPLAY_NAMES)

    return chart_data


def create_rq_chart(
    chart_data: pd.DataFrame,
    rq_definition: dict[str, str],
    chart_path: Path,
    subtitle: str = "(Evidence-Focused Prompt)",
) -> None:
    if chart_data.empty:
        return

    effect_order = chart_data["effect"].drop_duplicates().tolist()

    drug_labels = [DRUG_DISPLAY_NAMES[drug] for drug in DRUG_ORDER]

    sns.set_theme(style="whitegrid", font_scale=1.05)

    fig, axis = plt.subplots(
        figsize=(12, max(5.5, 2 * len(effect_order) + 2.5))
    )

    sns.barplot(
        data=chart_data,
        x="patient_mentions",
        y="effect",
        hue="drug_label",
        order=effect_order,
        hue_order=drug_labels,
        palette=DRUG_COLOURS,
        orient="h",
        ax=axis,
    )

    axis.set_title(
        rq_definition["title"] + "\n" + subtitle,
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    axis.set_xlabel("Number of patients reporting the effect")
    axis.set_ylabel("")

    maximum = max(1, int(chart_data["patient_mentions"].max()))

    axis.set_xlim(0, maximum * 1.25)

    axis.legend(title="Drug", loc="lower right", frameon=True)

    for container in axis.containers:
        labels = [
            str(int(value)) if value > 0 else ""
            for value in container.datavalues
        ]

        axis.bar_label(
            container, labels=labels, padding=4,
            fontsize=10, fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_rq_charts(
    df_results: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    charts_path = out_dir / cfg["charts_dir"]
    charts_path.mkdir(parents=True, exist_ok=True)

    all_mentions: list[pd.DataFrame] = []
    all_exclusions: list[pd.DataFrame] = []

    for rq_key, rq_definition in RQ_DEFINITIONS.items():
        mentions, exclusions = build_rq_mentions(
            df_results, rq_key, rq_definition,
        )

        if not mentions.empty:
            all_mentions.append(mentions)

        if not exclusions.empty:
            all_exclusions.append(exclusions)

    mentions_df = (
        pd.concat(all_mentions, ignore_index=True)
        if all_mentions
        else pd.DataFrame()
    )

    exclusions_df = (
        pd.concat(all_exclusions, ignore_index=True)
        if all_exclusions
        else pd.DataFrame(
            columns=[
                "patient_id",
                "drug",
                "excluded_effect",
                "reason",
            ]
        )
    )

    df_rq_frequency = build_rq_frequency(mentions_df, df_results)

    top_rows: list[dict[str, Any]] = []

    for rq_key, rq_definition in RQ_DEFINITIONS.items():
        top_effects = select_top_effects(
            df_rq_frequency, rq_key, int(cfg["top_n_effects"]),
        )

        if not top_effects:
            log.warning("No side effects available for %s", rq_definition["label"])
            continue

        chart_data = create_chart_data(
            df_rq_frequency, rq_key, top_effects,
        )

        chart_path = charts_path / rq_definition["filename"]

        create_rq_chart(chart_data, rq_definition, chart_path)

        log.info("Saved chart: %s", chart_path)

        for rank, effect in enumerate(top_effects, start=1):
            total_mentions = int(
                chart_data[chart_data["effect"] == effect][
                    "patient_mentions"
                ].sum()
            )

            top_rows.append(
                {
                    "research_question": rq_key,
                    "rq_label": rq_definition["label"],
                    "rank": rank,
                    "effect": effect,
                    "total_patient_mentions": total_mentions,
                }
            )

    return df_rq_frequency, pd.DataFrame(top_rows), exclusions_df


# ---------------------------------------------------------------------
# SWITCHING TABLE AND SANKEY CHART
# ---------------------------------------------------------------------

def explode_switches(df_results: pd.DataFrame) -> pd.DataFrame:
    """Unpack switches_json into one row per completed switch event."""
    successful = df_results[
        (df_results["status"].astype(str) == "ok")
        & (
            df_results["prompt_variant"].astype(str)
            == "switching_focused"
        )
        & (df_results["switch_occurred"] == True)  # noqa: E712
    ].copy()

    rows: list[dict[str, Any]] = []

    for _, row in successful.iterrows():
        switches = parse_switches_json(row.get("switches_json", "[]"))

        for entry in switches:
            if not isinstance(entry, dict):
                continue

            switch_from = normalise_drug(entry.get("switch_from", "none"))
            switch_to = normalise_drug(entry.get("switch_to", "none"))

            if (
                switch_from not in DRUG_ORDER
                or switch_to not in DRUG_ORDER
                or switch_from == switch_to
            ):
                continue

            rows.append(
                {
                    "patient_id": row["patient_id"],
                    "drug": row["drug"],
                    "switch_from": switch_from,
                    "switch_to": switch_to,
                    "switch_reason_category": str(
                        entry.get("switch_reason_category", "none")
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_switching_table(df_results: pd.DataFrame) -> pd.DataFrame:
    exploded = explode_switches(df_results)

    if exploded.empty:
        return pd.DataFrame(
            columns=[
                "switch_from",
                "switch_to",
                "switch_reason_category",
                "patient_mentions",
            ]
        )

    return (
        exploded.groupby(
            ["switch_from", "switch_to", "switch_reason_category"]
        )
        .agg(patient_mentions=("patient_id", "nunique"))
        .reset_index()
        .sort_values(
            ["patient_mentions", "switch_from", "switch_to"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )


def create_switching_sankey(
    df_switches: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
) -> Path | None:
    if df_switches.empty:
        return None

    try:
        import plotly.graph_objects as go
    except ImportError:
        log.warning("Plotly not installed: Sankey chart was skipped.")
        return None

    valid = df_switches[
        df_switches["switch_from"].isin(DRUG_ORDER)
        & df_switches["switch_to"].isin(DRUG_ORDER)
    ].copy()

    if valid.empty:
        return None

    labels = DRUG_ORDER

    node_ids = {drug: index for index, drug in enumerate(labels)}

    node_colours = {
        "liraglutide": "#3B8FC2",
        "tirzepatide": "#5A9A63",
        "dulaglutide": "#D4942C",
    }

    fig = go.Figure(
        data=[
            go.Sankey(
                node={
                    "pad": 25,
                    "thickness": 20,
                    "line": {"color": "black", "width": 0.5},
                    "label": [DRUG_DISPLAY_NAMES[drug] for drug in labels],
                    "color": [node_colours[drug] for drug in labels],
                },
                link={
                    "source": [
                        node_ids[row["switch_from"]]
                        for _, row in valid.iterrows()
                    ],
                    "target": [
                        node_ids[row["switch_to"]]
                        for _, row in valid.iterrows()
                    ],
                    "value": [
                        int(row["patient_mentions"])
                        for _, row in valid.iterrows()
                    ],
                    "label": [
                        str(row["switch_reason_category"])
                        for _, row in valid.iterrows()
                    ],
                    "color": "rgba(130, 130, 130, 0.35)",
                },
            )
        ]
    )

    fig.update_layout(
        title_text=(
            "Self-Reported Completed Switching Between Tracked GLP-1 Drugs"
        ),
        font_size=12,
        height=600,
    )

    chart_path = out_dir / cfg["charts_dir"] / "switching_sankey.html"

    fig.write_html(str(chart_path))

    return chart_path


# ---------------------------------------------------------------------
# LEVEL C: CAUSAL NARRATIVES
# ---------------------------------------------------------------------

def build_causal_narratives(
    df_deep_dive: pd.DataFrame,
    df_results: pd.DataFrame,
) -> pd.DataFrame:
    """One row per verified causal switch event, with Stage-1 corroboration."""
    if df_deep_dive.empty:
        return pd.DataFrame()

    stage1 = df_results[
        (df_results["status"].astype(str) == "ok")
        & (
            df_results["prompt_variant"].astype(str)
            == "evidence_focused"
        )
    ].set_index("patient_id")

    rows = []

    ok = df_deep_dive[df_deep_dive["status"].astype(str) == "ok"]

    for _, row in ok.iterrows():
        pid = str(row["patient_id"])

        stage1_effects = (
            split_effects(stage1.loc[pid, "all_side_effects"])
            if pid in stage1.index
            else []
        )

        for entry in parse_switches_json(
            row.get("causal_switches_json", "[]")
        ):
            motivating = [
                e for e in entry.get("motivating_effects", []) if e
            ]
            corroborated = sorted(set(motivating) & set(stage1_effects))

            rows.append(
                {
                    "patient_id": pid,
                    "cohort_drug": row["drug"],
                    "switch_from": entry.get("switch_from"),
                    "switch_to": entry.get("switch_to"),
                    "motivating_effects": "; ".join(motivating),
                    "explicit_causal_statement": entry.get(
                        "explicit_causal_statement"
                    ),
                    "temporal_order_confirmed": entry.get(
                        "temporal_order_confirmed"
                    ),
                    "severity_signals": "; ".join(
                        entry.get("severity_signals", [])
                    ),
                    "persistence_signals": "; ".join(
                        entry.get("persistence_signals", [])
                    ),
                    "evidence_quote": entry.get("evidence_quote", ""),
                    "corroborated_by_evidence_prompt": bool(corroborated),
                    "corroborated_effects": "; ".join(corroborated),
                    "confidence": row.get("confidence", ""),
                    "meets_level_c": bool(
                        motivating
                        and entry.get("explicit_causal_statement")
                        and entry.get("temporal_order_confirmed")
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_causal_frequency(
    df_narratives: pd.DataFrame,
    df_results: pd.DataFrame,
) -> pd.DataFrame:
    """Effect frequencies attributed to the STOPPED drug (switch_from)."""
    level_c = df_narratives[
        df_narratives["meets_level_c"] == True  # noqa: E712
    ]

    if level_c.empty:
        return pd.DataFrame()

    df_se = explode_side_effect_switches(df_results)

    if df_se.empty:
        return pd.DataFrame()

    denominators = (
        df_se.groupby("switch_from")["patient_id"]
        .nunique()
        .reset_index(name="patients_se_switched")
        .rename(columns={"switch_from": "drug"})
    )

    rows = [
        {
            "drug": r["switch_from"],
            "patient_id": r["patient_id"],
            "effect": effect,
        }
        for _, r in level_c.iterrows()
        for effect in split_effects(r["motivating_effects"])
    ]

    if not rows:
        return pd.DataFrame()

    df_frequency = (
        pd.DataFrame(rows)
        .groupby(["drug", "effect"])
        .agg(patient_mentions=("patient_id", "nunique"))
        .reset_index()
        .merge(denominators, on="drug", how="left")
    )

    df_frequency["pct_patients"] = (
        df_frequency["patient_mentions"]
        / df_frequency["patients_se_switched"]
        * 100
    ).round(1)

    df_frequency["research_question"] = "causal_switching"
    df_frequency["rq_label"] = CAUSAL_DEFINITION["label"]

    return df_frequency.sort_values(
        ["patient_mentions", "effect"],
        ascending=[False, True],
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# VALIDATION SUBSETS
# ---------------------------------------------------------------------

def create_validation_subset(
    df_results: pd.DataFrame,
    df_input: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    successful = df_results[
        df_results["status"].astype(str) == "ok"
    ].copy()

    merged = successful.merge(
        df_input[["patient_id", "patient_text", "permalinks"]],
        on="patient_id",
        how="left",
    )

    sampled_groups: list[pd.DataFrame] = []

    for prompt_variant, prompt_group in merged.groupby(
        "prompt_variant", sort=True,
    ):
        for drug, drug_group in prompt_group.groupby("drug", sort=True):
            sample_size = min(
                int(cfg["manual_validation_per_drug"]),
                len(drug_group),
            )

            sampled_groups.append(
                drug_group.sample(
                    n=sample_size,
                    random_state=int(cfg["random_seed"]),
                )
            )

    if not sampled_groups:
        return pd.DataFrame()

    validation = pd.concat(sampled_groups, ignore_index=True)

    columns = [
        "patient_id",
        "drug",
        "model",
        "prompt_variant",
        "primary_indication_label",
        "all_side_effects",
        "gi_side_effects",
        "psychiatric_side_effects",
        "rare_or_other_side_effects",
        "side_effect_confidence",
        "switch_occurred",
        "switches_json",
        "evidence_quote",
        "confidence",
        "patient_text",
        "permalinks",
    ]

    validation = validation[
        [c for c in columns if c in validation.columns]
    ].copy()

    # Reviewer schema: independent labels + set-based corrections.
    validation["review_se_present"] = ""
    validation["review_effects_confirmed"] = ""
    validation["review_effects_missed"] = ""
    validation["review_switch_present"] = ""
    validation["review_notes"] = ""

    return validation


def create_deep_dive_validation_subset(
    df_deep_dive: pd.DataFrame,
    df_input: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    if df_deep_dive.empty:
        return pd.DataFrame()

    successful = df_deep_dive[
        df_deep_dive["status"].astype(str) == "ok"
    ].copy()

    if successful.empty:
        return pd.DataFrame()

    merged = successful.merge(
        df_input[["patient_id", "patient_text", "permalinks"]],
        on="patient_id",
        how="left",
    )

    samples: list[pd.DataFrame] = []

    for drug, group in merged.groupby("drug", sort=True):
        sample_size = min(
            int(cfg["manual_validation_per_drug"]), len(group),
        )

        if sample_size:
            samples.append(
                group.sample(
                    n=sample_size,
                    random_state=int(cfg["random_seed"]),
                )
            )

    if not samples:
        return pd.DataFrame()

    validation = pd.concat(samples, ignore_index=True)

    columns = [
        "patient_id",
        "drug",
        "model",
        "side_effect_switch_count",
        "causal_switch_identified",
        "causal_switches_json",
        "confidence",
        "notes",
        "patient_text",
        "permalinks",
    ]

    validation = validation[
        [c for c in columns if c in validation.columns]
    ].copy()

    validation["review_causal_link"] = ""
    validation["review_temporal"] = ""
    validation["review_notes"] = ""

    return validation


# ---------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------

def estimate_cost(df_results: pd.DataFrame, cfg: dict[str, Any]) -> float:
    prompt_tokens = int(df_results["prompt_tokens"].fillna(0).sum())
    completion_tokens = int(df_results["completion_tokens"].fillna(0).sum())

    cost = (
        prompt_tokens / 1000 * float(cfg["cost_input_per_1k_tokens"])
        + completion_tokens / 1000 * float(cfg["cost_output_per_1k_tokens"])
    )

    return round(cost, 4)


def write_summary(
    df_input: pd.DataFrame,
    df_results: pd.DataFrame,
    df_top_effects: pd.DataFrame,
    df_switches: pd.DataFrame,
    df_narratives: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
) -> None:
    successful = df_results[
        df_results["status"].astype(str) == "ok"
    ].copy()

    estimated_cost = estimate_cost(successful, cfg)

    df_any_switch = successful[
        (successful["prompt_variant"] == "switching_focused")
        & (successful["switch_occurred"] == True)  # noqa: E712
    ]

    df_se = explode_side_effect_switches(successful)

    causal_patients = (
        df_narratives[
            df_narratives["meets_level_c"] == True  # noqa: E712
        ]["patient_id"].nunique()
        if not df_narratives.empty
        else 0
    )

    lines = [
        "# GLP-1 Reddit Analysis Summary",
        "",
        "Results are patient-reported Reddit signals extracted by GPT.",
        "They do not establish causality, incidence, comparative risk, "
        "or clinical diagnoses.",
        "",
        f"Unique patient records: {len(df_input)}",
        f"Prompt variants: {', '.join(cfg['prompt_variants'])} "
        "+ switch_reason_deep_dive (conditional)",
        f"Successful GPT runs: {len(successful)}",
        f"Estimated API cost: ${estimated_cost:.4f}",
        "",
        "## Causal Switching Funnel (Level C)",
        "",
        f"- Patients with any completed switch: "
        f"{df_any_switch['patient_id'].nunique()}",
        f"- Patients with a switch attributed to side effects: "
        f"{df_se['patient_id'].nunique() if not df_se.empty else 0}",
        f"- Patients with a verified causal narrative (explicit statement "
        f"+ temporal order): {causal_patients}",
        "",
        "## Top Side Effects",
        "",
    ]

    if df_top_effects.empty:
        lines.append("No side-effect data were available.")
    else:
        lines.append(df_top_effects.to_markdown(index=False))

    lines.extend(
        [
            "",
            "## Completed Drug Switches",
            "",
            "Each row represents one switch-pair-and-reason combination. "
            "A single patient reporting multiple sequential switches "
            "(e.g. Drug A -> Drug B -> Drug A) may contribute to more than "
            "one row below.",
            "",
        ]
    )

    if df_switches.empty:
        lines.append("No completed tracked-drug switches were extracted.")
    else:
        lines.append(df_switches.to_markdown(index=False))

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Side-effect frequencies and RQ4-RQ6 charts use the "
            "evidence-focused prompt only.",
            "The switching table and Sankey chart use the switching-focused "
            "prompt only.",
            "The causal chart and causal frequency table use the deep-dive "
            "prompt only, restricted to rows meeting Level C criteria "
            "(named motivating effects + explicit causal statement + "
            "temporal order confirmed).",
            "Causal effects are attributed to the STOPPED drug (switch_from).",
            "RQ5 excludes fatigue, tiredness, and weakness from psychiatric "
            "outcomes.",
            "Efficacy outcomes (weight change, appetite changes, "
            "glucose/A1C improvements) are excluded from side-effect counts "
            "by design; problematic variants (excessive/rapid/unintended "
            "weight loss) remain extractable.",
            "side_effect_confidence distinguishes symptoms the author states "
            "plainly ('confirmed') from symptoms the author explicitly "
            "reports experiencing but is unsure were caused by the "
            "medication ('speculative'). Both are retained as side-effect "
            "signals; consider reporting them separately in sensitivity "
            "analyses.",
        ]
    )

    summary_path = out_dir / cfg["summary_output"]

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------
# COMMAND-LINE ARGUMENTS
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run GLP-1 side-effect, switching, and causal deep-dive "
            "extraction, then create RQ charts and switching outputs."
        )
    )

    parser.add_argument("--input-file", default=CONFIG["input_file"])
    parser.add_argument("--output-dir", default=CONFIG["output_dir"])

    parser.add_argument(
        "--charts-only",
        action="store_true",
        help="Skip API calls and create tables/charts from existing CSVs.",
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help="Run paid API calls without asking for confirmation.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cfg = dict(CONFIG)
    cfg["input_file"] = args.input_file
    cfg["output_dir"] = args.output_dir

    input_path = Path(cfg["input_file"]).expanduser()
    out_dir = Path(cfg["output_dir"]).expanduser()

    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df_raw = pd.read_csv(input_path, encoding="utf-8")

    if df_raw.empty:
        raise ValueError("Input patient CSV is empty.")

    patient_id_column = find_patient_id_column(df_raw)
    drug_column = find_drug_column(df_raw)

    if "patient_text" not in df_raw.columns:
        raise ValueError("Input CSV is missing required patient_text column.")

    df_input = pd.DataFrame(
        {
            "patient_id": df_raw[patient_id_column].astype(str),
            "drug": df_raw[drug_column].apply(normalise_drug),
            "patient_text": df_raw["patient_text"].fillna("").astype(str),
            "primary_indication_label": df_raw.get(
                "primary_indication_label", "",
            ),
            "contribution_count": df_raw.get("contribution_count", 0),
            "total_word_count": df_raw.get("total_word_count", 0),
            "permalinks": df_raw.get("permalinks", ""),
        }
    )

    df_input = (
        df_input[df_input["drug"].isin(DRUG_ORDER)]
        .drop_duplicates(subset=["patient_id"])
        .reset_index(drop=True)
    )

    if df_input.empty:
        raise ValueError("No eligible patient records remain after drug filtering.")

    expected_calls = len(df_input) * len(cfg["prompt_variants"])

    log.info("Unique patient records loaded: %s", len(df_input))
    log.info("Maximum planned base API calls: %s", expected_calls)
    log.info(
        "Deep-dive calls (conditional) will be added for side-effect switchers."
    )

    results_path = out_dir / cfg["per_patient_output"]

    if args.charts_only:
        if not results_path.exists():
            raise FileNotFoundError(f"Results file not found: {results_path}")

        df_results = pd.read_csv(results_path, encoding="utf-8")

        log.info("Charts-only mode enabled.")

    else:
        if not args.yes:
            confirmation = input(
                f"This may make up to {expected_calls} paid API calls "
                "(plus conditional deep dives). Type yes to continue: "
            ).strip().lower()

            if confirmation != "yes":
                log.info("Cancelled.")
                return

        df_results = run_gpt_analysis(df_input, out_dir, cfg)

    if df_results.empty:
        raise ValueError("No GPT results are available for analysis.")

    # Analyse only the current model's rows (other models preserved on disk).
    df_results = df_results[
        df_results["model"].astype(str) == str(cfg["model"])
    ].copy()

    df_frequency = build_frequency_table(df_results)

    df_frequency.to_csv(
        out_dir / cfg["frequency_output"], index=False, encoding="utf-8",
    )

    df_rq_frequency, df_top_effects, df_exclusions = create_rq_charts(
        df_results, out_dir, cfg,
    )

    df_rq_frequency.to_csv(
        out_dir / cfg["rq_frequency_output"], index=False, encoding="utf-8",
    )

    df_top_effects.to_csv(
        out_dir / cfg["top_effects_output"], index=False, encoding="utf-8",
    )

    df_exclusions.to_csv(
        out_dir / cfg["rq5_exclusions_output"], index=False, encoding="utf-8",
    )

    df_switches = build_switching_table(df_results)

    df_switches.to_csv(
        out_dir / cfg["switching_output"], index=False, encoding="utf-8",
    )

    sankey_path = create_switching_sankey(df_switches, out_dir, cfg)

    if sankey_path is not None:
        log.info("Saved switching Sankey chart: %s", sankey_path)

    # ----- Level C deep dive -----
    deep_dive_path = out_dir / cfg["deep_dive_output"]

    if args.charts_only:
        df_deep_dive = (
            pd.read_csv(deep_dive_path, encoding="utf-8")
            if deep_dive_path.exists()
            else pd.DataFrame()
        )
    else:
        df_deep_dive = run_deep_dive_analysis(
            df_input, df_results, out_dir, cfg,
        )

    if not df_deep_dive.empty:
        df_deep_dive = df_deep_dive[
            df_deep_dive["model"].astype(str) == str(cfg["model"])
        ].copy()

    df_narratives = build_causal_narratives(df_deep_dive, df_results)

    df_narratives.to_csv(
        out_dir / cfg["causal_narratives_output"],
        index=False,
        encoding="utf-8",
    )

    df_causal_frequency = build_causal_frequency(df_narratives, df_results)

    df_causal_frequency.to_csv(
        out_dir / cfg["causal_frequency_output"],
        index=False,
        encoding="utf-8",
    )

    if not df_causal_frequency.empty:
        charts_path = out_dir / cfg["charts_dir"]

        top_causal = select_top_effects(
            df_causal_frequency, "causal_switching", int(cfg["top_n_effects"]),
        )

        if top_causal:
            create_rq_chart(
                create_chart_data(
                    df_causal_frequency, "causal_switching", top_causal,
                ),
                CAUSAL_DEFINITION,
                charts_path / CAUSAL_DEFINITION["filename"],
                subtitle="(Deep-Dive Prompt, Level C)",
            )

            log.info("Saved causal switching chart.")

    df_validation = create_validation_subset(df_results, df_input, cfg)

    df_validation.to_csv(
        out_dir / cfg["validation_output"], index=False, encoding="utf-8",
    )

    df_deep_dive_validation = create_deep_dive_validation_subset(
        df_deep_dive, df_input, cfg,
    )

    df_deep_dive_validation.to_csv(
        out_dir / cfg["deep_dive_validation_output"],
        index=False,
        encoding="utf-8",
    )

    write_summary(
        df_input=df_input,
        df_results=df_results,
        df_top_effects=df_top_effects,
        df_switches=df_switches,
        df_narratives=df_narratives,
        out_dir=out_dir,
        cfg=cfg,
    )

    log.info("=" * 65)
    log.info("Analysis completed.")
    log.info("Per-patient results: %s", out_dir / cfg["per_patient_output"])
    log.info("Deep-dive results: %s", deep_dive_path)
    log.info("Causal narratives: %s", out_dir / cfg["causal_narratives_output"])
    log.info("Side-effect charts: %s", out_dir / cfg["charts_dir"])
    log.info("Switching table: %s", out_dir / cfg["switching_output"])
    log.info("Manual validation CSV: %s", out_dir / cfg["validation_output"])
    log.info("Deep-dive validation CSV: %s", out_dir / cfg["deep_dive_validation_output"])
    log.info("=" * 65)


if __name__ == "__main__":
    main()
