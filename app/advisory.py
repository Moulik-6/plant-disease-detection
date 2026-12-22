"""
Grounded 102-class Integrated Pest Management (IPM) advisory engine (Stage 4) for AgriScan.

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
SUPPORTED_ADVISORY_LANGS = ("en", "te", "hi")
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

_LOCALIZED_SEVERITY_LABELS: Dict[str, Dict[str, str]] = {
    "te": {
        "healthy": "ఆరోగ్యకరం",
        "mild": "స్వల్ప",
        "moderate": "మధ్యస్థ",
        "severe": "తీవ్ర",
        "unknown": "అనిశ్చిత",
    },
    "hi": {
        "healthy": "स्वस्थ",
        "mild": "हल्का",
        "moderate": "मध्यम",
        "severe": "गंभीर",
        "unknown": "अज्ञात",
    },
}


def _normalize_lang(lang: Optional[str]) -> str:
    """Normalizes requested advisory language code to en, te, or hi."""
    if not isinstance(lang, str):
        return "en"
    code = lang.strip().lower().split("-")[0].split("_")[0]
    return code if code in SUPPORTED_ADVISORY_LANGS else "en"


def _resolve_localized_path(base_path: Path, lang: str) -> Optional[Path]:
    """Resolves sibling localized IPM sidecar path for non-English languages."""
    if lang == "en":
        return None
    stem = base_path.stem
    suffix = base_path.suffix or ".yaml"
    return base_path.with_name(f"{stem}.{lang}{suffix}")


def _pick_str(loc_map: Dict[str, Any], base_map: Dict[str, Any], key: str, default: str) -> str:
    val = loc_map.get(key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    base_val = base_map.get(key)
    if isinstance(base_val, str) and base_val.strip():
        return base_val.strip()
    return default


def _pick_list(
    loc_map: Dict[str, Any],
    base_map: Dict[str, Any],
    key: str,
    default: Optional[List[str]] = None,
) -> List[str]:
    loc_items = _as_str_list(loc_map.get(key))
    if loc_items:
        return loc_items
    base_items = _as_str_list(base_map.get(key))
    if base_items:
        return base_items
    return list(default) if default is not None else []


def _format_summary(
    lang: str,
    kind: str,
    crop: str,
    condition: str,
    severity_tier: Optional[str],
) -> str:
    """Formats localized summary text for each advisory mode."""
    tier_raw = severity_tier or "mild"
    tier_loc = _LOCALIZED_SEVERITY_LABELS.get(lang, {}).get(tier_raw, tier_raw)

    if lang == "te":
        if kind == "uncertain":
            return (
                f"{crop} ({condition}) కోసం నిర్ధారణ నమ్మకం తక్కువగా ఉంది. "
                "పొలంలో లక్షణాలు నిర్ధారించే వరకు రసాయన మందులు పిచికారీ చేయవద్దు."
            )
        if kind == "healthy":
            return f"{crop} ఆకులు ఆరోగ్యంగా కనిపిస్తున్నాయి. సాధారణ పంట పరిశీలన మరియు పరిశుభ్రతను కొనసాగించండి."
        if kind == "ipm_full":
            return (
                f"{crop} {condition} ({tier_loc} అంచనా తీవ్రత): పొలం పరిశుభ్రత, జీవ నియంత్రణ మరియు "
                "వ్యాధి పరిమితి దాటితే వ్యవసాయ విస్తరణ సిఫార్సు చేసిన క్రియాశీల పదార్థాలను ఉపయోగించండి."
            )
        if kind == "ipm_no_chem":
            return (
                f"{crop} {condition} ({tier_loc} అంచనా తీవ్రత): దీనిని నయం చేసే రసాయన పిచికారీ లేదు; "
                "వ్యాధి మొక్కల తొలగింపు, పరిశుభ్రత మరియు నివారణ చర్యలకు ప్రాధాన్యత ఇవ్వండి."
            )
        return (
            f"{crop} {condition} ({tier_loc} అంచనా తీవ్రత): రసాయన పిచికారీలకు ముందు సాగు నియంత్రణ "
            "మరియు సేంద్రీయ/జీవ పద్ధతులతో ప్రారంభించండి."
        )

    if lang == "hi":
        if kind == "uncertain":
            return (
                f"{crop} ({condition}) के लिए पहचान का भरोसा कम है। "
                "खेत में लक्षणों की पुष्टि होने तक रासायनिक छिड़काव न करें।"
            )
        if kind == "healthy":
            return f"{crop} की पत्तियां स्वस्थ दिखती हैं। नियमित निगरानी और फसल स्वच्छता जारी रखें।"
        if kind == "ipm_full":
            return (
                f"{crop} {condition} ({tier_loc} अनुमानित गंभीरता): खेत की सफाई, जैविक उपाय और "
                "आर्थिक सीमा पार होने पर कृषि विस्तार द्वारा अनुशंसित सक्रिय घटकों का उपयोग करें।"
            )
        if kind == "ipm_no_chem":
            return (
                f"{crop} {condition} ({tier_loc} अनुमानित गंभीरता): इसके लिए कोई उपचारात्मक रासायनिक "
                "छिड़काव लागू नहीं होता; संक्रमित पौधे हटाने, स्वच्छता और रोकथाम को प्राथमिकता दें।"
            )
        return (
            f"{crop} {condition} ({tier_loc} अनुमानित गंभीरता): रासायनिक छिड़काव से पहले "
            "कृषि-सांस्कृतिक नियंत्रण और जैविक/प्राकृतिक उपायों से शुरुआत करें।"
        )

    if kind == "uncertain":
        return (
            f"Uncertain match for {crop} ({condition}). Do not spray chemicals until "
            "symptoms are verified in person."
        )
    if kind == "healthy":
        return f"{crop} foliage appears healthy. Continue routine scouting and preventive crop hygiene."
    if kind == "ipm_full":
        return (
            f"{crop} {condition} ({tier_raw} proxy severity): combine field sanitation, "
            "biologicals, and targeted extension-approved active ingredients if threshold is met."
        )
    if kind == "ipm_no_chem":
        return (
            f"{crop} {condition} ({tier_raw} proxy severity): no curative chemical spray "
            "applies; prioritize strict roguing, sanitation, and prevention."
        )
    return (
        f"{crop} {condition} ({tier_raw} proxy severity): start with cultural controls and "
        "organic/biological options before considering synthetic sprays."
    )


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
    lang: str = "en",
) -> Optional[AdvisoryResult]:
    """
    Returns grounded IPM advisory guidance for a diagnosis, or `None` when rejected
    by pre-inference gates (`not_a_plant` / `poor_quality`).
    """
    if status in ("not_a_plant", "poor_quality"):
        return None

    norm_lang = _normalize_lang(lang)
    base_path = (cards_path or DEFAULT_IPM_CARDS_PATH).resolve()
    base_kb = _load_ipm_kb(str(base_path))
    loc_path = _resolve_localized_path(base_path, norm_lang)
    loc_kb = _load_ipm_kb(str(loc_path.resolve())) if loc_path is not None else {}

    base_cards = base_kb.get("cards") if isinstance(base_kb.get("cards"), dict) else {}
    loc_cards = loc_kb.get("cards") if isinstance(loc_kb.get("cards"), dict) else {}
    base_card = (
        base_cards.get(predicted_class)
        if isinstance(base_cards.get(predicted_class), dict)
        else {}
    )
    loc_card = (
        loc_cards.get(predicted_class)
        if isinstance(loc_cards.get(predicted_class), dict)
        else {}
    )

    crop, condition, parsed_healthy = parse_label(predicted_class)
    is_healthy = bool(healthy or parsed_healthy)
    safety_note = _pick_str(loc_kb, base_kb, "safety_note", DEFAULT_SAFETY_NOTE)

    if status in ("uncertain", "not_recognised"):
        base_triage = (
            base_kb.get("uncertain_triage")
            if isinstance(base_kb.get("uncertain_triage"), dict)
            else {}
        )
        loc_triage = (
            loc_kb.get("uncertain_triage")
            if isinstance(loc_kb.get("uncertain_triage"), dict)
            else {}
        )
        triage_steps = _pick_list(loc_triage, base_triage, "triage_steps", DEFAULT_TRIAGE_STEPS)
        if status == "uncertain":
            summary = _format_summary(norm_lang, "uncertain", crop, condition, severity_tier)
            symptoms = _pick_list(loc_card, base_card, "symptoms_to_verify")
        else:
            summary = _pick_str(
                loc_triage,
                base_triage,
                "summary",
                "Condition not recognised with sufficient confidence. Follow safe field triage before treating.",
            )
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
            summary=_format_summary(norm_lang, "healthy", crop, condition, severity_tier),
            symptoms_to_verify=_pick_list(loc_card, base_card, "symptoms_to_verify"),
            cultural_controls=_pick_list(loc_card, base_card, "cultural_controls"),
            organic_biological=_pick_list(loc_card, base_card, "organic_biological"),
            chemical_active_ingredients=[],
            prevention=_pick_list(loc_card, base_card, "prevention"),
            triage_steps=[],
            safety_note=safety_note,
        )

    # Confident diseased diagnosis: gate chemical active ingredients strictly on moderate/severe tier
    symptoms = _pick_list(loc_card, base_card, "symptoms_to_verify")
    cultural = _pick_list(loc_card, base_card, "cultural_controls")
    organic = _pick_list(loc_card, base_card, "organic_biological")
    prevention = _pick_list(loc_card, base_card, "prevention")
    chemicals = _pick_list(loc_card, base_card, "chemical_active_ingredients")

    allow_chemical = (status == "confident") and (severity_tier in ("moderate", "severe"))
    if allow_chemical:
        mode = "ipm_full"
        if chemicals:
            summary = _format_summary(norm_lang, "ipm_full", crop, condition, severity_tier)
        else:
            summary = _format_summary(norm_lang, "ipm_no_chem", crop, condition, severity_tier)
    else:
        mode = "cultural_first"
        chemicals = []
        summary = _format_summary(norm_lang, "cultural_first", crop, condition, severity_tier)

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
