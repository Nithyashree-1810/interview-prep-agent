"""Mask contact details before a resume goes to the LLM provider or into LangSmith traces."""
import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# a run of digits/spaces/dashes/brackets; only masked if it holds 10+ digits (see _phone)
_PHONE = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().-]{8,}\d(?![\w])")
_LINKEDIN = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/\S+", re.IGNORECASE)


def redact_pii(text: str) -> str:
    """Replace emails, phone numbers and LinkedIn URLs with placeholders. Names are NOT removed."""
    text = _EMAIL.sub("[email]", text)
    text = _LINKEDIN.sub("[linkedin]", text)

    def _phone(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return "[phone]" if len(digits) >= 10 else match.group(0)  # keep years, CGPA, short numbers

    return _PHONE.sub(_phone, text)
