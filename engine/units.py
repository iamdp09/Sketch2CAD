"""Feet-and-inches parsing.

Accepted: 5'6"  5' 6 1/2"  66"  5.5'  5'-6"  6 1/2  1/2"  and a bare number,
which means inches. Unicode primes and smart quotes are accepted.
"""

import math
import re

_NUM = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)$")
_INCHES = re.compile(r"^(?:(?P<whole>\d+(?:\.\d*)?|\.\d+))?\s*(?:(?P<num>\d+)/(?P<den>\d+))?$")


def _normalize(text: str) -> str:
    s = text.strip()
    for ch in "\u2032\u2019\u2018`":
        s = s.replace(ch, "'")
    for ch in "\u2033\u201d\u201c":
        s = s.replace(ch, '"')
    return s.replace("''", '"')


def _inches(part: str, original: str) -> float:
    part = part.strip()
    if '"' in part:
        if not part.endswith('"'):
            raise ValueError(f"cannot read length {original!r}")
        part = part[:-1].strip()
    m = _INCHES.match(part)
    if not part or not m or (m.group("whole") is None and m.group("num") is None):
        raise ValueError(f"cannot read length {original!r}")
    if m.group("whole") and m.group("num"):
        # "6 1/2" needs a space between the whole number and the fraction
        if not re.search(r"\d\s+\d+/", part) or "." in m.group("whole"):
            raise ValueError(f"cannot read length {original!r}")
    value = float(m.group("whole") or 0)
    if m.group("num"):
        den = int(m.group("den"))
        if den == 0:
            raise ValueError(f"cannot read length {original!r}: division by zero")
        value += int(m.group("num")) / den
    return value


def parse_length(text: str) -> float:
    """Parse a feet/inches string and return inches. Raises ValueError."""
    if not isinstance(text, str):
        raise ValueError("length must be text")
    s = _normalize(text)
    if not s or s.count("'") > 1 or s.count('"') > 1:
        raise ValueError(f"cannot read length {text!r}")
    if "'" in s:
        feet_part, rest = s.split("'", 1)
        feet_part = feet_part.strip()
        if not _NUM.match(feet_part):
            raise ValueError(f"cannot read length {text!r}")
        feet = float(feet_part)
        rest = rest.strip()
        if rest.startswith("-"):
            rest = rest[1:].strip()
            if not rest:
                raise ValueError(f"cannot read length {text!r}")
        inches = _inches(rest, text) if rest else 0.0
    else:
        feet = 0.0
        inches = _inches(s, text)
    total = feet * 12.0 + inches
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"length must be greater than zero, got {text!r}")
    return total


def format_length(inches: float) -> str:
    """Format inches as feet-and-inches to the nearest 1/16 (for messages)."""
    sixteenths = round(inches * 16)
    feet, rem = divmod(sixteenths, 12 * 16)
    whole, frac = divmod(rem, 16)
    if frac:
        g = math.gcd(frac, 16)
        inch = f"{whole} {frac // g}/{16 // g}" if whole else f"{frac // g}/{16 // g}"
    else:
        inch = f"{whole}"
    return f"{feet}'-{inch}\"" if feet else f"{inch}\""
