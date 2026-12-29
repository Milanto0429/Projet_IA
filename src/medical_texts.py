import re


INFORMATION_NOT_AVAILABLE = "Information non disponible"


def normalize_disease_name(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def display_description(text: object, review_flag: object) -> str:
    if review_flag != "non" or not isinstance(text, str) or not text.strip():
        return INFORMATION_NOT_AVAILABLE
    return text


def display_precaution(text: object, review_flag: object) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return INFORMATION_NOT_AVAILABLE
    if review_flag != "non":
        return None
    return text