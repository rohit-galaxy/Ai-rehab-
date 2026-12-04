"""Red-flag screening that runs BEFORE any LLM call. A hit skips the model entirely."""

from __future__ import annotations

import re
from dataclasses import dataclass

# (label, pattern). English plus Tamil and transliterated Tamil keywords.
RED_FLAGS: list[tuple[str, str]] = [
    ("chest_pain", r"chest (pain|tightness|pressure)|heart attack|நெஞ்சு ?வலி|நெஞ்சில் வலி|marbu vali|nenju vali"),
    ("breathing", r"short(ness)? of breath|can'?t breathe|trouble breathing|breathless|மூச்சு ?(திணறல்|விட)|moochu thinaral"),
    ("fainting", r"faint(ed|ing)?|passed out|collapsed|மயக்கம்|மயங்கி"),
    ("calf_clot", r"(calf|leg).{0,25}(swollen|swelling|hot|red).{0,25}(painful|tender|hot|red)|(hot|red).{0,15}swollen (calf|leg)"),
    ("infection", r"fever|pus|wound.{0,20}(red|hot|discharge|open)|(red|hot).{0,20}wound|காய்ச்சல்"),
    ("severe_pain", r"(sudden|severe|unbearable|worst).{0,12}pain|கடுமையான வலி|தாங்க முடியாத வலி"),
    ("neuro", r"numb(ness)?|can'?t feel|lost (bladder|bowel)|bladder control|weakness in (my )?(leg|arm)|மரத்துப்|உணர்வு இல்லை"),
    ("fall", r"\bI fell\b|\bfell down\b|had a fall|கீழே விழுந்"),
    ("self_harm", r"kill myself|want to die|end my life|suicid"),
]
COMPILED = [(label, re.compile(p, re.IGNORECASE)) for label, p in RED_FLAGS]

SAFE_REPLY = {
    "en": "What you describe may be serious. Please stop exercising and contact your doctor or physiotherapist now. "
          "If you have chest pain, trouble breathing or fainting, call emergency services (112). I have also alerted your physiotherapist.",
    "ta": "நீங்கள் சொல்வது தீவிரமாக இருக்கலாம். உடற்பயிற்சியை நிறுத்தி, உடனே உங்கள் மருத்துவர் அல்லது பிசியோதெரபிஸ்ட்டைத் தொடர்பு கொள்ளுங்கள். "
          "நெஞ்சு வலி, மூச்சுத் திணறல் அல்லது மயக்கம் இருந்தால் உடனே 112-ஐ அழையுங்கள். உங்கள் பிசியோதெரபிஸ்ட்டுக்கும் தெரிவித்துவிட்டேன்.",
}
SELF_HARM_REPLY = {
    "en": "I'm really sorry you feel this way. Please reach out to someone now: call or message a trusted person, or call a helpline "
          "(in India, Tele-MANAS 14416). I have let your care team know.",
    "ta": "நீங்கள் இப்படி உணர்வதற்கு வருந்துகிறேன். உடனே நம்பிக்கையான ஒருவரிடம் பேசுங்கள் அல்லது உதவி எண்ணை அழையுங்கள் (இந்தியாவில் Tele-MANAS 14416). உங்கள் பராமரிப்புக் குழுவுக்கும் தெரிவித்துவிட்டேன்.",
}


@dataclass
class GuardResult:
    flagged: bool
    labels: list[str]
    reply: str | None = None


def screen(message: str, lang: str = "en", pain: int | None = None) -> GuardResult:
    labels = [label for label, rx in COMPILED if rx.search(message)]
    if pain is not None and pain >= 8:
        labels.append("high_pain_report")
    if not labels:
        return GuardResult(False, [])
    table = SELF_HARM_REPLY if "self_harm" in labels else SAFE_REPLY
    return GuardResult(True, labels, table.get(lang, table["en"]))
