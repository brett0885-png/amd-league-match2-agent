"""Post-processing: turn raw OCR lines into the exact string the brief grades.

Rules implemented (see CONTRACT.md):
- Lines are read top to bottom and joined with a single space.
- US plate jurisdiction banners/slogans printed AROUND the number are dropped.
- Chinese plate province character + letter are KEPT (part of the registration).
- Words printed on a sign stay (SPEED LIMIT 65); no labels, units or
  explanation are ever added.
"""

import re
import unicodedata

# Banner / slogan phrases, compared after normalize(). A line that is exactly
# one of these is furniture around a plate number, never the answer.
BANNERS = {
    "CALIFORNIA", "TEXAS", "NEWYORK", "FLORIDA", "ILLINOIS", "OHIO",
    "THELONESTARSTATE", "THEGOLDENSTATE", "EMPIRESTATE", "SUNSHINESTATE",
    "THEGRANDCANYONSTATE", "GRANDCANYONSTATE", "PEACHSTATE", "GEORGIA",
    "ARIZONA", "COLORADO", "WASHINGTON", "OREGON", "NEVADA", "UTAH",
    "PENNSYLVANIA", "KEYSTONESTATE", "VIRGINIA", "MARYLAND", "MICHIGAN",
    "GREATLAKES", "INDIANA", "WISCONSIN", "MINNESOTA", "MISSOURI",
    "NORTHCAROLINA", "SOUTHCAROLINA", "ALABAMA", "TENNESSEE", "KENTUCKY",
}

_STRIP_CHARS = set("-.·_ \t\r\n")


def normalize(text: str) -> str:
    """The brief's normalization: uppercase, whitespace out, '- . · _' out."""
    text = unicodedata.normalize("NFKC", text).upper()
    return "".join(ch for ch in text if ch not in _STRIP_CHARS and not ch.isspace())


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def _is_plate_core(norm: str) -> bool:
    """A registration-looking token: letter+digit mix, or CJK-led plate."""
    if not norm:
        return False
    if _has_cjk(norm):
        # Chinese plate: province char, a letter, then alphanumerics.
        return bool(re.match(r"^[\u4e00-\u9fff][A-Z][A-Z0-9]{4,6}$", norm))
    return (
        4 <= len(norm) <= 8
        and any(ch.isdigit() for ch in norm)
        and any(ch.isalpha() for ch in norm)
    )


def _is_banner_line(norm: str) -> bool:
    return norm in BANNERS


def assemble(lines):
    """lines: list of (y, text, conf). Returns (final_text, kept_lines)."""
    ordered = sorted(lines, key=lambda t: t[0])
    norms = [normalize(t) for _, t, _ in ordered]

    has_plate_core = any(_is_plate_core(n) for n in norms)

    kept = []
    for (y, text, conf), norm in zip(ordered, norms):
        if not norm:
            continue
        if _is_banner_line(norm):
            continue  # jurisdiction furniture around a plate number
        if has_plate_core and norm.isalpha() and not _has_cjk(norm) and len(norm) >= 4:
            # An alpha-only line next to a registration core is a banner or
            # slogan (e.g. CALIFORNIA over 7ABC123). Sign words are safe:
            # SPEED LIMIT's companion line is digits-only, not a plate core,
            # and multi-line warning signs have no plate core at all.
            continue
        kept.append((y, text, conf))

    final = " ".join(t.strip() for _, t, _ in kept)
    final = re.sub(r"\s+", " ", final).strip()
    return final, kept
