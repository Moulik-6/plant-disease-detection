"""
Grounded 38-class Integrated Pest Management (IPM) advisory engine (Stage 4) for AgriScan.

Loads curated crop-condition IPM cards from `app/knowledge/ipm_cards.yaml` and applies
strict severity- and confidence-gating:
  - `not_a_plant` / `poor_quality`: returns `None`
  - `uncertain` / `not_recognised`: safe triage only, never chemical active ingredients
  - `confident` + `healthy`: preventive scouting & crop-hygiene maintenance
  - `confident` + diseased + `mild`/`unknown`: cultural + organic/biological first
  - `confident` + diseased + `moderate`/`severe`: full IPM including chemical active ingredients
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from app.labels import parse_label

DEFAULT_IPM_CARDS_PATH = Path(__file__).resolve().parent / "knowledge" / "ipm_cards.yaml"
DEFAULT_SAFETY_NOTE = (
    "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis "
    "in the field and strictly follow local agricultural extension label rates, crop-stage "
    "restrictions, protective equipment rules, and pre-harvest intervals (PHI)."
)
DEFAULT_TRIAGE_STEPS: List[str] = [
    "Retake a close-up, sharp photo of a single affected leaf in bright indirect daylight.",
    "Inspect leaf undersides, stems, crown/collar, and roots for insects, webbing, ooze, or rot.",
    "Check recent irrigation, fertilizer burn, or micronutrient deficiency patterns across the field.",
    "Share clear photos and field history with a local agronomist or Krishi Vigyan Kendra (KVK) before treating.",
]


@dataclass(frozen=True)
class AdvisoryResult:
    """Structured IPM advisory output attached to a diagnosis response."""

    class_name: str
    crop: str
    condition: str
    healthy: bool
    advisory_mode: str  # "healthy_maintenance" | "cultural_first" | "ipm_full" | "uncertain_triage"
    summary: str
    symptoms_to_verify: List[str] = field(default_factory=list)
    cultural_controls: List[str] = field(default_factory=list)
    organic_biological: List[str] = field(default_factory=list)
    chemical_active_ingredients: List[str] = field(default_factory=list)
    prevention: List[str] = field(default_factory=list)
    triage_steps: List[str] = field(default_factory=list)
    safety_note: str = DEFAULT_SAFETY_NOTE


@lru_cache(maxsize=4)
def _load_ipm_kb(path_str: str) -> Dict[str, Any]:
    """Loads and caches the IPM YAML knowledge base from disk."""
    target = Path(path_str)
    if not target.is_file():
        return {}
    with open(target, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    return data


def _as_str_list(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def get_advisory(
    predicted_class: str,
    healthy: bool,
    status: str,
    severity_tier: Optional[str] = None,
    cards_path: Optional[Path] = None,
) -> Optional[AdvisoryResult]:
    """
    Returns grounded IPM advisory guidance for a diagnosis, or `None` when rejected
    by pre-inference gates (`not_a_plant` / `poor_quality`).
    """
    if status in ("not_a_plant", "poor_quality"):
        return None

    kb_path = str((cards_path or DEFAULT_IPM_CARDS_PATH).resolve())
    kb = _load_ipm_kb(kb_path)
    cards = kb.get("cards") if isinstance(kb.get("cards"), dict) else {}
    card = cards.get(predicted_class) if isinstance(cards.get(predicted_class), dict) else {}

    crop, condition, parsed_healthy = parse_label(predicted_class)
    is_healthy = bool(healthy or parsed_healthy)
    safety_note = str(kb.get("safety_note") or DEFAULT_SAFETY_NOTE).strip()

    if status in ("uncertain", "not_recognised"):
        triage_block = kb.get("uncertain_triage") if isinstance(kb.get("uncertain_triage"), dict) else {}
        triage_steps = _as_str_list(triage_block.get("triage_steps")) or list(DEFAULT_TRIAGE_STEPS)
        if status == "uncertain":
            summary = (
                f"Uncertain match for {crop} ({condition}). Do not spray chemicals until "
                "symptoms are verified in person."
            )
            symptoms = _as_str_list(card.get("symptoms_to_verify"))
        else:
            summary = str(
                triage_block.get("summary")
                or "Condition not recognised with sufficient confidence. Follow safe field triage before treating."
            ).strip()
            symptoms = []

        return AdvisoryResult(
            class_name=predicted_class,
            crop=crop,
            condition=condition,
            healthy=False if status == "not_recognised" else is_healthy,
            advisory_mode="uncertain_triage",
            summary=summary,
            symptoms_to_verify=symptoms,
            cultural_controls=[],
            organic_biological=[],
            chemical_active_ingredients=[],
            prevention=[],
            triage_steps=triage_steps,
            safety_note=safety_note,
        )

    if is_healthy:
        return AdvisoryResult(
            class_name=predicted_class,
            crop=crop,
            condition=condition,
            healthy=True,
            advisory_mode="healthy_maintenance",
            summary=f"{crop} foliage appears healthy. Continue routine scouting and preventive crop hygiene.",
            symptoms_to_verify=_as_str_list(card.get("symptoms_to_verify")),
            cultural_controls=_as_str_list(card.get("cultural_controls")),
            organic_biological=_as_str_list(card.get("organic_biological")),
            chemical_active_ingredients=[],
            prevention=_as_str_list(card.get("prevention")),
            triage_steps=[],
            safety_note=safety_note,
        )

    # Confident diseased diagnosis: gate chemical active ingredients strictly on moderate/severe tier
    symptoms = _as_str_list(card.get("symptoms_to_verify"))
    cultural = _as_str_list(card.get("cultural_controls"))
    organic = _as_str_list(card.get("organic_biological"))
    prevention = _as_str_list(card.get("prevention"))
    chemicals = _as_str_list(card.get("chemical_active_ingredients"))

    allow_chemical = (status == "confident") and (severity_tier in ("moderate", "severe"))
    if allow_chemical:
        mode = "ipm_full"
        if chemicals:
            summary = (
                f"{crop} {condition} ({severity_tier} proxy severity): combine field sanitation, "
                "biologicals, and targeted extension-approved active ingredients if threshold is met."
            )
        else:
            summary = (
                f"{crop} {condition} ({severity_tier} proxy severity): no curative chemical spray "
                "applies; prioritize strict roguing, sanitation, and prevention."
            )
    else:
        mode = "cultural_first"
        chemicals = []
        tier_label = severity_tier or "mild"
        summary = (
            f"{crop} {condition} ({tier_label} proxy severity): start with cultural controls and "
            "organic/biological options before considering synthetic sprays."
        )

    return AdvisoryResult(
        class_name=predicted_class,
        crop=crop,
        condition=condition,
        healthy=False,
        advisory_mode=mode,
        summary=summary,
        symptoms_to_verify=symptoms,
        cultural_controls=cultural,
        organic_biological=organic,
        chemical_active_ingredients=chemicals,
        prevention=prevention,
        triage_steps=[],
        safety_note=safety_note,
    )
