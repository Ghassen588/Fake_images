"""Turns an MRZ issuing-state code (ICAO 9303) into a country name and flag."""
from __future__ import annotations

import pycountry

# ICAO codes that are not plain ISO 3166-1 alpha-3
_ICAO_SPECIAL = {
    "D": ("Germany", "DE"),
    "GBD": ("United Kingdom (Overseas Territories Citizen)", "GB"),
    "GBN": ("United Kingdom (National Overseas)", "GB"),
    "GBO": ("United Kingdom (Overseas Citizen)", "GB"),
    "GBP": ("United Kingdom (Protected Person)", "GB"),
    "GBS": ("United Kingdom (Subject)", "GB"),
    "UNO": ("United Nations Organization", None),
    "UNA": ("United Nations Specialized Agency", None),
    "UNK": ("Kosovo (UNMIK)", "XK"),
    "EUE": ("European Union", "EU"),
    "XOM": ("Sovereign Military Order of Malta", None),
    "XXA": ("Stateless person", None),
    "XXB": ("Refugee (1951 Convention)", None),
    "XXC": ("Refugee (other)", None),
    "XXX": ("Unspecified nationality", None),
    "RKS": ("Kosovo", "XK"),
    "UTO": ("Utopia (ICAO specimen)", None),
}


def _flag(alpha2: str | None) -> str:
    if not alpha2 or len(alpha2) != 2:
        return "🏳"
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in alpha2.upper())


def resolve_country(code: str) -> dict:
    """Return {code, name, alpha2, flag, known} for any ICAO / ISO code or country name."""
    raw = (code or "").strip().upper().replace("<", "")
    if raw in _ICAO_SPECIAL:
        name, a2 = _ICAO_SPECIAL[raw]
        return {"code": raw, "name": name, "alpha2": a2, "flag": _flag(a2), "known": True}

    country = None
    try:
        if len(raw) == 3:
            country = pycountry.countries.get(alpha_3=raw)
        elif len(raw) == 2:
            country = pycountry.countries.get(alpha_2=raw)
        if country is None and raw:
            country = pycountry.countries.lookup(code.strip())
    except LookupError:
        country = None

    if country is None:
        return {"code": raw, "name": "Unknown issuing state", "alpha2": None, "flag": _flag(None), "known": False}

    name = getattr(country, "common_name", None) or country.name
    return {"code": country.alpha_3, "name": name, "alpha2": country.alpha_2, "flag": _flag(country.alpha_2), "known": True}
