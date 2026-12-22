"""F6: Rule-grounded vernacular generation with automated Safety Verifier & Web Speech TTS."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from agrisense.dss.paow import PAOWPlanResult
from agrisense.fusion.pw_cpsi import PWCPSIResult
from agrisense.i18n.loader import load_locale
from src.advisory.action_advisor import AdvisoryPlan


BANNED_PRESCRIPTION_PATTERNS = (
    r"\b\d+\s*(ml|g|kg|l)\s*/\s*(l|litre|acre|ha)\b",  # chemical dose patterns
    r"\b(roundup|bavistin|confidor|coragen|monocrotophos|chlorpyrifos)\b",  # brand/chemical names
)


@dataclass(frozen=True)
class SafetyAtom:
    atom_id: str
    required_keywords_by_lang: Dict[str, Tuple[str, ...]]
    description: str


@dataclass(frozen=True)
class ActionPlanFacts:
    crop: str
    growth_stage: str
    pause_spray: bool
    shift_irrigation: bool
    stage_blocks_leaf_wash: bool
    safe_spray_window_ist: str
    cpsi_band: str
    is_data_unknown_or_stale: bool
    safety_atoms: List[SafetyAtom]


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    missing_atom_ids: List[str]
    banned_matches: List[str]
    used_fallback_template: bool
    final_text: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def build_action_plan_facts(
    advisory: AdvisoryPlan,
    paow: PAOWPlanResult,
    cpsi: PWCPSIResult,
    is_data_unknown_or_stale: bool = False,
) -> ActionPlanFacts:
    """Extract language-neutral safety-critical facts from deterministic DSS engines."""
    spray_wins = paow.windows_by_operation.get("pesticide_spray") or []
    safe_win = (
        f"{spray_wins[0].start_ist_hour:02d}:00-{spray_wins[0].end_ist_hour:02d}:00"
        if spray_wins
        else "NONE"
    )
    stage_blocks_wash = any(k in advisory.growth_stage for k in ("Flowering", "Fruiting", "Maturity"))

    atoms: List[SafetyAtom] = [
        SafetyAtom(
            atom_id="MANDATORY_LABEL_KVK_OVERRIDE",
            required_keywords_by_lang={
                "en": ("label", "officer"),
                "hi": ("लेबल", "अधिकारी"),
                "mr": ("लेबल", "अधिकारी"),
            },
            description="Product label and local agriculture officer always override.",
        ),
        SafetyAtom(
            atom_id="NO_BURN_ALTERNATIVES",
            required_keywords_by_lang={
                "en": ("do not burn",),
                "hi": ("न जलाएं",),
                "mr": ("जाळू नका",),
            },
            description="Never advise when to burn; promote residue alternatives.",
        ),
    ]

    if advisory.acid_burn_guard_active:
        atoms.append(
            SafetyAtom(
                atom_id="PAUSE_SPRAY_GUARD",
                required_keywords_by_lang={
                    "en": ("pause", "spray"),
                    "hi": ("रोकें", "छिड़काव"),
                    "mr": ("थांबवा", "फवारणी"),
                },
                description="Pause pesticide/foliar sprays during acid/plume risk.",
            )
        )

    if advisory.irrigation_shift_recommended:
        atoms.append(
            SafetyAtom(
                atom_id="SHIFT_IRRIGATION_WINDOW",
                required_keywords_by_lang={
                    "en": ("05:30", "17:30"),
                    "hi": ("05:30", "17:30"),
                    "mr": ("०५:३०", "१७:३०"),
                },
                description="Shift irrigation to morning/evening window.",
            )
        )

    if safe_win != "NONE":
        atoms.append(
            SafetyAtom(
                atom_id="SAFE_SPRAY_TIME_WINDOW",
                required_keywords_by_lang={
                    "en": (safe_win,),
                    "hi": (safe_win,),
                    "mr": (safe_win,),
                },
                description="Exact safe spray window must survive rendering.",
            )
        )

    if is_data_unknown_or_stale:
        atoms.append(
            SafetyAtom(
                atom_id="UNKNOWN_STALE_DATA_GUARD",
                required_keywords_by_lang={
                    "en": ("unknown",),
                    "hi": ("अज्ञात",),
                    "mr": ("अज्ञात",),
                },
                description="Missing/stale data must be flagged as unknown, never clean.",
            )
        )

    return ActionPlanFacts(
        crop=advisory.crop,
        growth_stage=advisory.growth_stage,
        pause_spray=advisory.acid_burn_guard_active,
        shift_irrigation=advisory.irrigation_shift_recommended,
        stage_blocks_leaf_wash=stage_blocks_wash,
        safe_spray_window_ist=safe_win,
        cpsi_band=cpsi.stress_band,
        is_data_unknown_or_stale=is_data_unknown_or_stale,
        safety_atoms=atoms,
    )


def render_vetted_template(facts: ActionPlanFacts, lang: str = "en") -> str:
    """Render deterministic, safety-complete text from vetted i18n locale templates."""
    code = lang.strip().lower()
    if code not in {"en", "hi", "mr"}:
        code = "en"
    loc = load_locale(code)

    lines: List[str] = [
        f"[{facts.crop} | {facts.growth_stage} | Stress: {facts.cpsi_band} (indicative)]",
    ]
    if facts.is_data_unknown_or_stale:
        lines.append(loc["unknown_data_warning"])

    lines.append(loc["action_pause_spray"] if facts.pause_spray else loc["action_safe_spray"])
    if facts.safe_spray_window_ist != "NONE":
        lines.append(f"Window (IST): {facts.safe_spray_window_ist}")

    lines.append(loc["action_shift_irrigation"] if facts.shift_irrigation else loc["action_regular_irrigation"])
    lines.append(loc["action_no_burn_reminder"])
    lines.append(loc["mandatory_disclaimer"])
    return "\n".join(lines)


def verify_and_render_advisory(
    facts: ActionPlanFacts,
    candidate_text: str | None = None,
    lang: str = "en",
) -> VerificationResult:
    """Verify every safety atom survives in candidate_text; fallback to vetted template on failure."""
    code = lang.strip().lower()
    if code not in {"en", "hi", "mr"}:
        code = "en"

    vetted = render_vetted_template(facts, code)
    text_to_check = candidate_text if candidate_text is not None else vetted
    lowered = text_to_check.lower()

    missing: List[str] = []
    for atom in facts.safety_atoms:
        req_tokens = atom.required_keywords_by_lang.get(code, ())
        if not all(tok.lower() in lowered for tok in req_tokens):
            missing.append(atom.atom_id)

    banned: List[str] = []
    for pat in BANNED_PRESCRIPTION_PATTERNS:
        if re.search(pat, text_to_check, flags=re.IGNORECASE):
            banned.append(pat)

    passed = (len(missing) == 0) and (len(banned) == 0)
    if passed:
        return VerificationResult(
            passed=True,
            missing_atom_ids=[],
            banned_matches=[],
            used_fallback_template=False,
            final_text=text_to_check,
        )

    return VerificationResult(
        passed=False,
        missing_atom_ids=missing,
        banned_matches=banned,
        used_fallback_template=True,
        final_text=vetted,
    )


def build_browser_tts_button_html(speech_text: str, lang: str = "mr") -> str:
    """Generate zero-dependency browser Web Speech API button with mr-IN -> hi-IN fallback."""
    safe_js_text = speech_text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")
    preferred = {"mr": "mr-IN", "hi": "hi-IN", "en": "en-IN"}.get(lang.strip().lower(), "mr-IN")
    return f"""
    <button type="button" onclick="agrisenseSpeak('{safe_js_text}', '{preferred}')"
      style="background:#1B7A43;color:#fff;border:none;padding:10px 16px;border-radius:8px;font-weight:700;cursor:pointer;">
      🔊 Listen / ऐका / सुनें ({preferred})
    </button>
    <script>
      function agrisenseSpeak(text, preferredLang) {{
        if (!('speechSynthesis' in window)) {{ alert('Speech not supported in this browser.'); return; }}
        window.speechSynthesis.cancel();
        var voices = window.speechSynthesis.getVoices();
        var match = voices.find(v => v.lang === preferredLang) ||
                    voices.find(v => v.lang.startsWith(preferredLang.slice(0,2))) ||
                    voices.find(v => v.lang.startsWith('hi')) ||
                    voices.find(v => v.lang.startsWith('en'));
        var u = new SpeechSynthesisUtterance(text);
        u.lang = match ? match.lang : (preferredLang === 'mr-IN' ? 'hi-IN' : preferredLang);
        if (match) u.voice = match;
        u.rate = 0.92;
        window.speechSynthesis.speak(u);
      }}
    </script>
    """
