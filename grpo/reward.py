"""verl custom reward function: the reward the curation measures with and comparison runs train with.

The measurement (curate/measure.py) scores every sampled answer with ``compute_score``, the reference audit
(curate/pool.py) checks every reference against it, and the comparison runs train with it
(sites/gb10/comparison/run_grpo.sh)::

    reward.custom_reward_function.path=grpo/reward.py
    reward.custom_reward_function.name=compute_score   (default)

Train the final model with the same reward the data was measured with, or the measured pass rates don't apply.

Based on OpenEuroLLM's oellm_grpo reward (github.com/AnnLo/oellm_grpo), unchanged for its verifiers; adds a
text fallback when math-verify can't parse a single boxed answer equal to the reference, digit-based
comparison for tiny numbers, and the ``gsm8k``
verifier (score_gsm8k): math-verify as for math, plus a fallback for a boxed plain number with a currency
sign, thousands separators or a unit word ("\\$1,250", "18 dollars"), also after "####" or "The answer is:".

Dispatches on ``extra_info["verifier"]``. Verifiers ``ifeval``, ``logic`` and
``workbench`` need external checkers and raise NotImplementedError.

The ``science`` verifier (score_science) reads a number with a unit on both sides, converts the answer into the
reference's unit and accepts a relative error (rel_tol, 2% by default, in ``extra_info["verifier_kwargs"]``);
references that are expressions go to math-verify. Pure Python, no extra files. ``mcqa`` is oellm_grpo's,
unchanged: the last match of the row's ``output_regex`` against the reference letter.

The ``code`` verifier runs programs with grpo/code_runner.py (keep it next to this file), with the settings in
``extra_info["verifier_kwargs"]``: language, time and memory limits, and whether the score needs all tests or
the `cap` tests with the longest inputs. ``score_details`` gives the curation the failure reasons as well.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any


def _final_answer_text(solution_str: str) -> str:
    """Drop a reasoning block so answers quoted while thinking are not graded."""
    return solution_str.rsplit("</think>", 1)[-1]


def _boxed_all(text: str) -> list[str]:
    """Contents of every \\boxed{...} in text, braces balanced."""
    out, i = [], text.find("\\boxed")
    while i >= 0:
        j = text.find("{", i)
        if j < 0:
            break
        depth = 0
        for k in range(j, len(text)):
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            if depth == 0:
                out.append(text[j + 1:k])
                break
        else:
            break
        i = text.find("\\boxed", k)
    return out


def _normalize(s: str) -> str:
    """Spelling-level normalization for comparing an answer with the reference as text."""
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "").replace("\\dfrac", "\\frac")
    return re.sub(r"\s+", "", s).rstrip(".").lower()


_SCI_NUMBER = re.compile(
    r"^\s*([-+−]?)\s*(\d+(?:\.\d*)?|\.\d+)\s*(?:(?:\\times|\\cdot|×|\*)\s*10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?"
    r"|[eE]([-+]?\d+))?")


def _number_with_precision(s: str):
    """(value, significant digits) of a leading number like 1.4 \\times 10^{-20}, 3.2e-19, -0.05; else None."""
    m = _SCI_NUMBER.match(s.replace("{,}", "").replace(",", ""))
    if not m:
        return None
    sign, mant, exp = m.group(1), m.group(2), m.group(3) or m.group(4) or "0"
    digits = mant.replace(".", "").lstrip("0") or "0"
    value = float(mant) * 10 ** int(exp.replace("−", "-"))
    return (-value if sign in "-−" and sign else value), max(len(digits), 1)


def _tiny_number_score(answer: str, ground_truth: str) -> float | None:
    """Score references below 1e-12 by significant digits; None if the reference isn't such a number.

    math-verify compares numbers to a fixed number of decimal places, so every number below ~1e-15 equals
    every other (base12: an answer of 1.37e-19 matched a reference of 1.4e-20, and answers on such problems
    averaged 0.63 against 0.08 for other science problems). Here the boxed answer must round to the
    reference at the lower of the two precisions, at least 2 digits (1.37e-20 matches 1.4e-20, 6.63e-34
    matches 6.626e-34; 1.37e-19 and 7e-34 don't).
    """
    ref = _number_with_precision(_normalize(ground_truth))
    if ref is None or ref[0] == 0 or abs(ref[0]) >= 1e-12:
        return None
    boxed = _boxed_all(answer)
    if len(set(boxed)) != 1:
        return 0.0
    ans = _number_with_precision(_normalize(boxed[0]))
    if ans is None:
        return 0.0
    (r, sig_ref), (a, sig_ans) = ref, ans
    sig = min(sig_ref, max(sig_ans, 2))  # a rounded answer (6.63 for 6.626) is fine; one digit (7e-34) isn't
    from math import floor, log10

    half_unit = 0.5 * 10 ** (floor(log10(abs(r))) - sig + 1)
    return float(abs(a - r) <= half_unit * 1.0001)


def score_math(solution_str: str, ground_truth: str) -> float:
    """math-verify, with two corrections found by checking base12's answers (not in the original):

    - references below 1e-12 are compared by significant digits (_tiny_number_score);
    - if math-verify says no, a single boxed answer that equals the reference as text is accepted
      (math-verify can't parse some notation, e.g. \\lg 2 vs \\lg2, or words such as Lys-Thr). Only when
      the answer has exactly one distinct boxed value: an answer that boxes several candidates scores 0,
      as it does with math-verify.
    """
    from verl.utils.reward_score import math_verify

    answer = _final_answer_text(solution_str)
    tiny = _tiny_number_score(answer, ground_truth)
    if tiny is not None:
        return tiny
    score = math_verify.compute_score(answer, ground_truth)
    if score < 1:
        boxed = set(_boxed_all(answer))
        if len(boxed) == 1 and _normalize(ground_truth) and _normalize(boxed.pop()) == _normalize(ground_truth):
            return 1.0
    return score


_GSM8K_NUMBER = re.compile(r"(-?\d+(?:\.\d+)?)\.?(?:[a-z]+)*")


def _plain_number(boxed: str) -> float | None:
    """A boxed GSM8K answer read as one number, else None.

    Accepts a currency sign, thousands separators, a percent sign and trailing unit words
    ("\\$1,250", "18 \\text{ dollars}", "18 dollars", "45\\%"). Anything else (an expression, two
    numbers, "5 hours and 30 minutes") is not a plain number and stays at math-verify's verdict.
    """
    s = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}", r" \1 ", boxed)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("{,}", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s).lower()
    m = _GSM8K_NUMBER.fullmatch(s)
    return float(m.group(1)) if m else None


def score_gsm8k(solution_str: str, ground_truth: str) -> float:
    """math-verify (as score_math); if it says no, a single boxed plain number equal to the reference.

    GSM8K references are integers (verl's conversion strips the thousands separators). The fallback reads
    the single distinct boxed value; without one, the text after a final "####" (GSM8K's own format, which
    Prelude uses in ~10% of answers) or a closing "The answer is: ..." line. Several boxed values: no fallback.
    """
    score = score_math(solution_str, ground_truth)
    if score >= 1:
        return score
    final = _final_answer_text(solution_str)
    boxed = set(_boxed_all(final))
    if len(boxed) > 1:
        return score
    if boxed:
        candidate = boxed.pop()
    else:  # GSM8K's own "#### 12" format, or a closing "The answer is: 12" line
        m = re.search(r"####\s*([^\n]+)\s*$", final) or re.search(r"answer is:?\s*([^\n]+?)\.?\s*$", final, re.I)
        if not m:
            return score
        candidate = m.group(1)
    value = _plain_number(candidate)
    try:
        reference = float(ground_truth.replace(",", ""))
    except ValueError:
        return score
    return float(value is not None and abs(value - reference) < 1e-6)


def score_mcqa(solution_str: str, ground_truth: str, kwargs: dict[str, Any]) -> float:
    matches = re.findall(kwargs["output_regex"], _final_answer_text(solution_str))
    return float(bool(matches) and matches[-1].strip().upper() == ground_truth.strip().upper())


# ---- science: numbers with units (verifier "science") ----
#
# Science references are mostly a number with a unit written by hand: "8.4 x 10-2 M", "2.679 x 10²³",
# "1.82e-2 (M.s)^-1", "48 degrees Celcius", "5.62 μC", "0.099Joule", "566/18 m/s". math-verify reads none of
# these (it scores \boxed{3.2 \text{ m/s}} against "3.2 m/s" as 0) and compares numbers by decimal places.
# score_science reads number and unit on both sides, converts the answer into the reference's unit, and accepts a
# relative error up to rel_tol (or, with round_tol, anything that rounds to the reference at the reference's own
# precision, at most max_round_tol). References that are not a number (expressions) go to score_math.

_SCI_DIMS = 7   # m, kg, s, A, K, mol, cd


def _dims(m=0, kg=0, s=0, A=0, K=0, mol=0, cd=0):
    return (m, kg, s, A, K, mol, cd)


_D0 = _dims()
_ENERGY, _POWER, _FORCE, _PRESSURE = _dims(2, 1, -2), _dims(2, 1, -3), _dims(1, 1, -2), _dims(-1, 1, -2)
# symbol: (factor to SI, dimensions, takes SI prefixes)
_UNITS = {
    "m": (1.0, _dims(m=1), True), "g": (1e-3, _dims(kg=1), True), "s": (1.0, _dims(s=1), True),
    "A": (1.0, _dims(A=1), True), "K": (1.0, _dims(K=1), True), "mol": (1.0, _dims(mol=1), True),
    "cd": (1.0, _dims(cd=1), False), "Hz": (1.0, _dims(s=-1), True), "N": (1.0, _FORCE, True),
    "Pa": (1.0, _PRESSURE, True), "J": (1.0, _ENERGY, True), "W": (1.0, _POWER, True),
    "C": (1.0, _dims(s=1, A=1), True), "V": (1.0, _dims(2, 1, -3, -1), True), "F": (1.0, _dims(-2, -1, 4, 2), True),
    "Ω": (1.0, _dims(2, 1, -3, -2), True), "S": (1.0, _dims(-2, -1, 3, 2), True), "Wb": (1.0, _dims(2, 1, -2, -1), True),
    "T": (1.0, _dims(0, 1, -2, -1), True), "H": (1.0, _dims(2, 1, -2, -2), True),
    "eV": (1.602176634e-19, _ENERGY, True), "L": (1e-3, _dims(m=3), True), "l": (1e-3, _dims(m=3), True),
    "M": (1e3, _dims(m=-3, mol=1), True), "cal": (4.184, _ENERGY, True), "Cal": (4184.0, _ENERGY, False),
    "Wh": (3600.0, _ENERGY, True), "bar": (1e5, _PRESSURE, True), "atm": (101325.0, _PRESSURE, False),
    "Torr": (133.322368, _PRESSURE, False), "torr": (133.322368, _PRESSURE, False),
    "mmHg": (133.322387, _PRESSURE, False), "cmHg": (1333.22387, _PRESSURE, False),
    "inHg": (3386.389, _PRESSURE, False), "mmWC": (9.80665, _PRESSURE, False),
    "cmWC": (98.0665, _PRESSURE, False), "inWC": (249.08891, _PRESSURE, False), "psi": (6894.757, _PRESSURE, False),
    "min": (60.0, _dims(s=1), False), "h": (3600.0, _dims(s=1), False), "hr": (3600.0, _dims(s=1), False),
    "day": (86400.0, _dims(s=1), False), "wk": (604800.0, _dims(s=1), False),
    "yr": (3.15576e7, _dims(s=1), False), "Å": (1e-10, _dims(m=1), False),
    "amu": (1.66053906660e-27, _dims(kg=1), False), "Da": (1.66053906660e-27, _dims(kg=1), True),
    "rad": (1.0, _D0, True), "sr": (1.0, _D0, False), "°": (3.141592653589793 / 180, _D0, False),
    "rev": (2 * 3.141592653589793, _D0, False), "rpm": (2 * 3.141592653589793 / 60, _dims(s=-1), False),
    "ft": (0.3048, _dims(m=1), False), "in": (0.0254, _dims(m=1), False), "mi": (1609.344, _dims(m=1), False),
    "yd": (0.9144, _dims(m=1), False), "lb": (0.45359237, _dims(kg=1), False), "lbf": (4.4482216, _FORCE, False),
    "oz": (0.028349523, _dims(kg=1), False), "gal": (3.785411784e-3, _dims(m=3), False),
    "qt": (9.46352946e-4, _dims(m=3), False), "mph": (0.44704, _dims(m=1, s=-1), False),
    "knot": (0.514444, _dims(m=1, s=-1), False), "hp": (745.7, _POWER, False), "BTU": (1055.06, _ENERGY, False),
    "ftlbf": (1.3558179483, _ENERGY, False), "erg": (1e-7, _ENERGY, False), "dyn": (1e-5, _FORCE, False),
    "ly": (9.4607304725808e15, _dims(m=1), False), "AU": (1.495978707e11, _dims(m=1), False),
    "pc": (3.0857e16, _dims(m=1), True), "gauss": (1e-4, _dims(0, 1, -2, -1), False),
    "Bq": (1.0, _dims(s=-1), True), "Ci": (3.7e10, _dims(s=-1), True), "Gy": (1.0, _dims(2, 0, -2), True),
    "Sv": (1.0, _dims(2, 0, -2), True), "tonne": (1000.0, _dims(kg=1), False), "ton": (907.18474, _dims(kg=1), False),
    "cc": (1e-6, _dims(m=3), False), "%": (0.01, _D0, False), "ppm": (1e-6, _D0, False), "ppb": (1e-9, _D0, False),
    "°C": (1.0, _dims(K=1), False), "°F": (5 / 9, _dims(K=1), False), "#": (1.0, _D0, False),
}
_OFFSETS = {"°C": 273.15, "°F": 255.3722222222}   # absolute temperatures: only for a lone °C or °F
_PREFIXES = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2,
             "da": 1e1, "d": 1e-1, "c": 1e-2, "m": 1e-3, "µ": 1e-6, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
             "a": 1e-18}
_WORDS = {"meter": "m", "metre": "m", "gram": "g", "second": "s", "sec": "s", "ampere": "A", "amp": "A",
          "kelvin": "K", "mole": "mol", "hertz": "Hz", "newton": "N", "pascal": "Pa", "joule": "J", "watt": "W",
          "coulomb": "C", "volt": "V", "farad": "F", "ohm": "Ω", "siemen": "S", "siemens": "S", "weber": "Wb",
          "tesla": "T", "henry": "H", "henrie": "H", "electronvolt": "eV", "electron-volt": "eV", "liter": "L",
          "litre": "L", "molar": "M", "calorie": "cal", "atmosphere": "atm", "minute": "min", "hour": "h",
          "day": "day", "week": "wk", "year": "yr", "angstrom": "Å", "radian": "rad", "degree": "°", "deg": "°",
          "revolution": "rev", "foot": "ft", "feet": "ft", "inch": "in", "inche": "in", "mile": "mi", "yard": "yd",
          "pound": "lb", "ounce": "oz", "gallon": "gal", "horsepower": "hp", "light-year": "ly", "lightyear": "ly",
          "parsec": "pc", "gauss": "gauss", "curie": "Ci", "becquerel": "Bq", "sievert": "Sv", "tonne": "tonne", "celsius": "°C", "celcius": "°C", "fahrenheit": "°F",
          "dalton": "Da", "knot": "knot", "secs": "s", "hrs": "h", "mins": "min", "yrs": "yr", "lbs": "lb",
          "mph": "mph", "rpm": "rpm", "kph": "km/h"}
_WORD_PREFIXES = {"kilo": "k", "mega": "M", "giga": "G", "tera": "T", "milli": "m", "micro": "µ", "nano": "n",
                  "pico": "p", "femto": "f", "centi": "c", "deci": "d", "hecto": "h"}
# counted things: dimensionless, so "2.98e20 molecules" equals "2.98 \times 10^{20}"
_COUNTS = {"molecule", "atom", "ion", "electron", "photon", "particle", "nucleus", "nuclei", "proton", "neutron",
           "cell", "unit", "time", "cycle", "turn", "loop", "fringe", "decay", "count", "oscillation", "wavelength",
           "half-life", "generation", "individual", "people", "person", "organism", "bacteria", "bacterium"}
_UNKNOWN_ATOMS = {"pH", "dB", "pOH", "pKa"}   # look like prefix + unit, are not units

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_TEXT_CMD = re.compile(r"\\(?:text|textrm|textnormal|textit|textbf|mathrm|mathit|mathbf|mathsf|operatorname|mbox|rm)\s*"
                       r"\{((?:[^{}]|\{[^{}]*\})*)\}")   # one level of braces inside: \mathrm{m\,s^{-1}}
_NUM_RE = r"(?:\d{1,3}(?:,\d{3})+(?![\d,])|\d+)(?:\.\d*)?|\.\d+"
_SCI_NUM = re.compile(
    rf"^\s*([+-]?)\s*({_NUM_RE})"
    r"(?:\s*(?:[x×*]|\\times|\\cdot|·)\s*10\s*(?:\^\s*\{?\s*\(?\s*([+-]?\d+)\s*\)?\s*\}?|([+-]\d+)(?![\d.]))"
    r"|\s*[eE]\s*([+-]?\d+)(?![\d.]))?")
_POW10 = re.compile(r"^\s*([+-]?)\s*10\s*\^\s*\{?\s*\(?\s*([+-]?\d+)\s*\)?\s*\}?")


def _sci_clean(s: str) -> str:
    """LaTeX and typography reduced to plain text: \\text{}, \\mathrm{} unwrapped, µ/μ/\\mu, Ω, °, superscript digits,
    unicode minus, WebInstruct's {eq} markup, "x = " before the value, a final period."""
    s = str(s).replace("{eq}", " ").replace("{/eq}", " ").replace("$", " ")
    for _ in range(3):
        s = _TEXT_CMD.sub(r" \1 ", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\displaystyle", "")
    s = re.sub(r"\\[,;:! ]|~|\\quad|\\qquad", " ", s)
    s = re.sub(r"\\(?:mu|micro)\b\s*", "µ", s).replace("μ", "µ")
    s = re.sub(r"\\Omega\b\s*", "Ω", s).replace("Ω", "Ω")
    s = re.sub(r"\\(?:AA|angstrom)\b|\\mathring\s*\{\s*A\s*\}", "Å", s).replace("Å", "Å")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|\\circ|\\degree|\^\s*°|º", "°", s)
    s = s.replace("\\%", "%").replace("\\#", "#")
    s = s.replace("−", "-").replace("–", "-").replace("\\times", " × ").replace("\\cdot", " · ").replace("⋅", "·")
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m.group(0).translate(_SUPERSCRIPT), s)
    s = s.replace("{,}", ",").replace("\\{", "{").replace("\\}", "}")
    for sep in ("\\approx", "≈", "\\simeq", "\\sim", "≃"):   # "v \approx 3.2 m/s": the value after the last sign
        if sep in s:
            s = s.rsplit(sep, 1)[1]
    if s.count("=") and not re.search(r"[<>]", s):           # "v_f = 3.2 m/s", "E = mc^2 = 9e16 J": the last part
        s = s.rsplit("=", 1)[1]
    s = re.sub(r"^\s*(?:about|approximately|approx\.?|roughly|around)\s+", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip().rstrip(".").strip()


def _unit_words(u: str) -> str:
    """Spelled-out units in symbols: "degrees Celsius" -> °C, "square meters" -> m^2, "foot-pounds" -> ftlbf,
    "J per mol" -> J/mol, "g of NaCl" -> g."""
    u = re.sub(r"\b(mm|cm|in)(?:ch(?:es)?)?\s*(?:of\s+)?(?:Hg|mercury)\b", r"\1Hg", u)        # "mm Hg", "mm of Hg"
    u = re.sub(r"\b(mm|cm|in)(?:ch(?:es)?)?\s*(?:of\s+)?(?:H\s*_?\s*[{(]?2[})]?\s*O|water)\b", r"\1WC", u)   # "cm H2O": water column
    u = re.sub(r"\b(k?g)\s*[·*.]?\s*°?\s*C\b", r"\1 °C", u)   # "J/g C", "J/g°C": per degree, not per coulomb
    u = re.split(r"\s+of\s+|\s+in\s+the\s+|\s+for\s+|\s+at\s+", u, maxsplit=1)[0]
    u = re.sub(r"(?:°|\b(?:deg|degree)s?)\s*(?:c\b|celsius|celcius|centigrade)", "°C", u, flags=re.I)
    u = re.sub(r"(?:°|\b(?:deg|degree)s?)\s*(?:f\b|fahrenheit)", "°F", u, flags=re.I)
    u = re.sub(r"\b(?:ft|foot|feet)[\s\-·*.]*(?:lb|lbs|pound|pounds)f?\b|\b(?:lb|lbs|pound|pounds)f?[\s\-·*.]*(?:ft|foot|feet)\b",
               "ftlbf", u, flags=re.I)
    u = re.sub(r"\blight[\s-]?years?\b", "ly", u, flags=re.I)
    u = re.sub(r"\belectron[\s-]?volts?\b", "eV", u, flags=re.I)
    u = re.sub(r"\bper\b", "/", u, flags=re.I)
    u = re.sub(r"\b(?:square|sq\.?)\s+([A-Za-zµΩÅ]+)", r"\1^2", u, flags=re.I)
    u = re.sub(r"\bcubic\s+([A-Za-zµΩÅ]+)", r"\1^3", u, flags=re.I)
    u = re.sub(r"([A-Za-zµΩÅ]+)\s+squared\b", r"\1^2", u, flags=re.I)
    u = re.sub(r"([A-Za-zµΩÅ]+)\s+cubed\b", r"\1^3", u, flags=re.I)
    u = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", u)
    u = re.sub(r"\bms\s*\^?\s*\{?\s*\(?-\s*([12])\b\)?\}?", r"m s^-\1", u)   # "ms^-2" in mechanics means m s^-2
    return u.replace("{", "(").replace("}", ")").strip()


def _atom(a: str):
    """(factor, dims, symbol) of one unit symbol or word, or None if unknown."""
    if a in _UNKNOWN_ATOMS:
        return None
    if a in _UNITS:
        return _UNITS[a][0], _UNITS[a][1], a
    if len(a) > 1:
        got = _prefixed(a)
        if got:
            return got[0], got[1], a
    low = a.lower()
    for w in (low, low[:-1] if low.endswith("s") else None, low[:-2] if low.endswith("es") else None):
        if not w or len(w) < 2:
            continue
        if w in _COUNTS:
            return 1.0, _D0, "#"
        if w in _WORDS and _WORDS[w] in _UNITS:
            sym = _WORDS[w]
            return _UNITS[sym][0], _UNITS[sym][1], sym
        for wp, p in _WORD_PREFIXES.items():
            if w.startswith(wp) and w[len(wp):] in _WORDS and _UNITS.get(_WORDS[w[len(wp):]], (0, 0, False))[2]:
                sym = _WORDS[w[len(wp):]]
                return _PREFIXES[p] * _UNITS[sym][0], _UNITS[sym][1], p + sym
    if len(a) >= 2 and a.isalpha() and a.lower() not in _WORDS:   # "Nm", "kgm", "molK": two symbols written together
        for i in range(1, len(a)):
            left, right = a[:i], a[i:]
            if left in _UNKNOWN_ATOMS or right in _UNKNOWN_ATOMS:
                continue
            x = _UNITS.get(left) or _prefixed(left)
            y = _UNITS.get(right) or _prefixed(right)
            if x and y:
                return x[0] * y[0], tuple(p + q for p, q in zip(x[1], y[1])), a
    return None


def _prefixed(a: str):
    for p in sorted(_PREFIXES, key=len, reverse=True):
        base = a[len(p):]
        if a.startswith(p) and base and base in _UNITS and _UNITS[base][2]:
            return _PREFIXES[p] * _UNITS[base][0], _UNITS[base][1], True
    return None


_ATOM_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZµΩÅ°%#")


def _read_exponent(u: str, i: int):
    """An exponent after '^' at u[i:]: ^2, ^-1, ^(-1), ^ 1/2. (value, next index) or (None, i)."""
    m = re.match(r"\s*\(?\s*([+-]?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?\s*\)?", u[i:])
    if not m:
        return None, i
    x = float(m.group(1)) / (float(m.group(2)) if m.group(2) else 1.0)
    return x, i + m.end()


def _parse_unit(u: str):
    """(factor, dims, offset) of a unit text; (1, dimensionless, 0) for ""; None if any part is unknown.
    Products by space, ·, *, '.', '-'; '/' puts every following factor (to the next ')') in the denominator, as
    in "J/mol K"; exponents ^2, ^-1, ^{-1} and written on the symbol (m2, s-1); parentheses."""
    u = _unit_words(u)
    if not u:
        return 1.0, _D0, 0.0
    stack = [[1.0, [0.0] * _SCI_DIMS, False]]   # factor, dims, dividing (after a '/')
    last = None                                   # (factor, dims, sign) of the last term, for a following ^
    atoms = []

    def add(f, d, sign):
        top = stack[-1]
        top[0] *= f ** sign
        for k in range(_SCI_DIMS):
            top[1][k] += d[k] * sign

    i, n = 0, len(u)
    while i < n:
        c = u[i]
        if c.isspace() or c in "·*×" or (c == "." and not u[i + 1:i + 2].isdigit()):
            i += 1
        elif c == "-" and (i + 1 >= n or not u[i + 1].isdigit()):
            i += 1
        elif c == "(":
            stack.append([1.0, [0.0] * _SCI_DIMS, False])
            last, i = None, i + 1
        elif c == ")":
            if len(stack) < 2:
                return None
            f, d, _ = stack.pop()
            sign = -1 if stack[-1][2] else 1
            add(f, d, sign)
            last, i = (f, tuple(d), sign), i + 1
        elif c == "/":
            stack[-1][2] = True
            i += 1
        elif c == "^":
            x, j = _read_exponent(u, i + 1)
            if x is None or last is None:
                return None
            f, d, sign = last
            add(f, d, sign * (x - 1))     # the term was added once already
            last, i = None, j
        elif c in _ATOM_CHARS:
            j = i
            while j < n and u[j] in _ATOM_CHARS:
                j += 1
            got = _atom(u[i:j])
            if got is None:
                return None
            atoms.append(got[2])
            sign = -1 if stack[-1][2] else 1
            add(got[0], got[1], sign)
            last = (got[0], got[1], sign)
            m = re.match(r"-?\d+(?![\d.])", u[j:])   # m2, s-1, cm3
            if m:
                add(got[0], got[1], sign * (float(m.group(0)) - 1))
                last, j = None, j + m.end()
            i = j
        else:
            return None
    if len(stack) != 1:
        return None
    f, d, _ = stack[0]
    temp_only = abs(d[4] - 1) < 1e-9 and not any(d[:4]) and not any(d[5:])
    offset = _OFFSETS.get(atoms[0], 0.0) if len(atoms) == 1 and temp_only else 0.0
    return f, tuple(round(x, 6) for x in d), offset


def _unit_text_ok(rest: str, parsed) -> bool:
    """Is the text after a number a unit (known or not), rather than more of an expression or a second value?
    "2.13 g of NaHCO3 and 7.92 g of Na2CO3", "i - j", "x + 1" are not."""
    r = rest.replace("{", "(").replace("}", ")")
    r = re.sub(r"\^\s*\(?\s*[+-]?\d+(?:\.\d+)?(?:\s*/\s*\d+)?\s*\)?", "", r)
    r = re.sub(r"(?<=[A-Za-zµΩÅ)])-?\d+", "", r)          # m2, s-1, CO2
    if re.search(r"\d", r) or re.search(r"\b(?:and|or)\b|[+=<>,;]| - |\\|[π√∞]|\bpi\b", r):
        return False   # more math ("1175\pi inches per minute" is 1175π, not 1175 in an unknown unit)
    if not re.search(r"[A-Za-zµΩÅ°%#]", r):
        return False
    if parsed is None:   # unknown words are fine ("water molecules"); unknown single letters are variables
        if any(len(w) == 1 and w not in _UNITS for w in re.findall(r"[A-Za-zµΩÅ°%#]+", r)):
            return False
    return True


_SAFE_NAMES = {"pi": 3.141592653589793, "e": 2.718281828459045}


def _eval_numeric(expr: str):
    """A numeric LaTeX/plain expression (\\frac{\\sqrt{3}}{2}, 2\\pi, 1/(42*pi)*10^(-2)) as a float; None otherwise."""
    import ast
    import math

    s = expr.strip()
    if not s or len(s) > 80:
        return None
    for _ in range(3):   # innermost first: \frac{\sqrt{3}}{2}
        s = re.sub(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"((\1)**0.5)", s)
        s = re.sub(r"\\sqrt\s*(\d+(?:\.\d+)?)", r"((\1)**0.5)", s)
        s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\[dt]?frac\s*(\d)\s*(\d)", r"((\1)/(\2))", s)   # \frac12
    s = s.replace("\\pi", " pi ").replace("π", " pi ").replace("×", "*").replace("·", "*").replace("^", "**")
    if re.search(r"\d\s+\d", s):   # "1.5 10^{-11}", "20 086": ambiguous, not read
        return None
    s = s.replace("{", "(").replace("}", ")").replace(" ", "")
    s = re.sub(r"(?<=\d)(?=[a-z(])|(?<=\))(?=[\d(a-z])|(?<=pi)(?=[\d(])", "*", s)   # implicit products
    if re.search(r"[^0-9.+\-*/()a-z]", s) or set(re.findall(r"[a-z]+", s)) - set(_SAFE_NAMES):
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None
    ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Add, ast.Sub, ast.Mult,
          ast.Div, ast.Pow, ast.USub, ast.UAdd)
    if not all(isinstance(n, ok) for n in ast.walk(tree)):
        return None
    if any(isinstance(n, ast.Constant) and not isinstance(n.value, (int, float)) for n in ast.walk(tree)):
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name):
            return _SAFE_NAMES[n.id]
        if isinstance(n, ast.UnaryOp):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        a, b = ev(n.left), ev(n.right)
        if isinstance(n.op, ast.Pow):
            if abs(b) > 400 or (a < 0 and b != int(b)):
                raise ValueError
            return a ** b
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}.get(type(n.op)) if not isinstance(n.op, ast.Div) else a / b

    try:
        v = ev(tree)
        return v if isinstance(v, float) and math.isfinite(v) else None
    except (ValueError, ZeroDivisionError, OverflowError, KeyError, TypeError):
        return None


_ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br
Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re
Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr""".split())
_FORMULA = re.compile(r"((?:[A-Z][a-z]?\d*|\((?:[A-Z][a-z]?\d*)+\)\d*)+)(?:\d?[+-])?(?:\((?:aq|s|l|g)\))?")
_ELECTRON = re.compile(r"(?:e[-−⁻]|electrons?)")


def _chem_dims(*pairs):
    return {_dims(**d) for d in pairs}


# what a substance can follow: "52.9 g Al", "0.1 M HCl", "2.5 mol O2", "1.2 atm N2", "-890 kJ/mol CH4"
_SUBSTANCE_BASES = _chem_dims({}, dict(kg=1), dict(mol=1), dict(m=3), dict(m=-3, mol=1), dict(m=-3, kg=1),
                              dict(kg=1, mol=-1), dict(kg=-1, mol=1), dict(m=-1, kg=1, s=-2),
                              dict(m=2, kg=1, s=-2, mol=-1), dict(m=2, kg=1, s=-2))
# a lone symbol that is also a unit ("g C" but "kJ/mol K") counts as a substance only after a plain amount
_SUBSTANCE_PURE = _chem_dims({}, dict(kg=1), dict(mol=1), dict(m=3))


def _split_substance(rest: str):
    """("g", "Al") for "g Al": a chemical formula (or e-) written after the unit names the substance and is not part
    of the unit; read as units, "g Al" would be g·A·L and "g H2" gram-henry². (rest, None) when there is none."""
    r = re.sub(r"\s*_\s*\{?\s*(\d+)\s*\}?", r"\1", rest)
    r = re.sub(r"\^\s*\{?\s*(\d*[+-])\s*\}?", r"\1", r).strip()
    parts = r.rsplit(None, 1)
    if len(parts) != 2:
        return rest, None
    base, last = parts
    m = _FORMULA.fullmatch(last)
    is_formula = bool(m) and all(el in _ELEMENTS for el in re.findall(r"[A-Z][a-z]?", m.group(1)))
    if not is_formula and not _ELECTRON.fullmatch(last):
        return rest, None
    pb = _parse_unit(base)
    if pb is None or pb[1] not in _SUBSTANCE_BASES or (not any(pb[1]) and pb[0] != 1.0):
        return rest, None   # "° C" is degrees Celsius: of the dimensionless units only counts ("atoms") qualify
    if re.fullmatch(r"[A-Z][a-z]?", last) and _parse_unit(last) is not None and pb[1] not in _SUBSTANCE_PURE:
        return rest, None   # "kJ/mol K" is per kelvin; "g C" and "mol N2" name a substance
    return base, last


def sci_quantity(text: str):
    """A number with an optional unit: {"value", "unit" (text), "parsed" ((factor, dims, offset), None if the unit is
    unknown), "half_ulp" (half a unit of the last digit written, None for computed values)}, or None."""
    s = _sci_clean(text)
    if not s:
        return None
    m = _SCI_NUM.match(s)
    value = half = None
    rest = s
    if m and m.group(2):
        mant = m.group(2).replace(",", "")
        exp = int((m.group(3) or m.group(4) or m.group(5) or "0").replace("−", "-"))
        value = float(mant) * 10.0 ** exp * (-1 if m.group(1) == "-" else 1)
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        half = 0.5 * 10.0 ** (exp - decimals)
        rest = s[m.end():]
        frac = re.match(rf"\s*/\s*({_NUM_RE})(?![\d.]|\s*[x×*]\s*10)", rest)   # "566/18 m/s"
        if frac and not m.group(3) and not m.group(4) and not m.group(5):
            den = float(frac.group(1).replace(",", ""))
            if den:
                value, half, rest = value / den, None, rest[frac.end():]
    else:
        m10 = _POW10.match(s)
        if m10:
            value = (-1.0 if m10.group(1) == "-" else 1.0) * 10.0 ** int(m10.group(2))
            half, rest = None, s[m10.end():]
    if value is not None:
        rest = rest.strip()
        if not rest:
            return {"value": value, "unit": "", "parsed": (1.0, _D0, 0.0), "half_ulp": half}
        rest = re.sub(r"\s*_\s*\{?\s*(\d+)\s*\}?(?:\s+(?=[A-Z]))?", r"\1", rest)   # H _2 O, O_2 -> H2O, O2
        rest, subst = _split_substance(rest)
        parsed = _parse_unit(rest)
        if len(rest) <= 40 and _unit_text_ok(rest, parsed):
            out = {"value": value, "unit": rest, "parsed": parsed, "half_ulp": half}
            if subst:
                out["substance"] = subst
            return out
    # computed values: \frac{\sqrt{3}}{2} m, 2\pi \times 10^{-3} s: split where the rest is a known unit
    cuts = sorted({len(s)} | {i for i in range(1, len(s)) if s[i - 1] in " })" and s[i] not in " "}, reverse=True)
    for i in cuts:
        v = _eval_numeric(s[:i])
        if v is None:
            continue
        unit, _ = _split_substance(s[i:].strip())
        parsed = _parse_unit(unit)
        if unit and (parsed is None or not _unit_text_ok(unit, parsed)):
            continue
        return {"value": v, "unit": unit, "parsed": parsed, "half_ulp": None}
    return None


SCIENCE_DEFAULTS = {"rel_tol": 0.02, "round_tol": True, "max_round_tol": 0.05, "units": "convert"}


_MARKER = re.compile(r"(?:final\s+answer|\banswer)\s*\**\s*(?:is\b|[:：])", re.I)
_MATH_SPAN = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$|\$(.+?)\$", re.S)


def _distinct_values(texts: list[str]) -> list[str]:
    out, seen = [], []
    for t in texts:
        q = sci_quantity(t)
        key = (round(q["value"], 12), _sci_clean(q["unit"])) if q else _sci_clean(t)
        if key not in seen:
            seen.append(key)
            out.append(t)
    return out


def _marked(final: str):
    """An unboxed final answer the model marked: "#### 3" on the last line, or the paragraph after the last
    "Final Answer:" / "answer is" (its one bold or math value with a number, else the paragraph itself if it is a
    number). (text, how) or None; (None, "several") if the paragraph has different values."""
    lines = [x for x in final.strip().split("\n") if x.strip()]
    if lines:
        m = re.fullmatch(r"\s*####\s*(.+?)\s*", lines[-1])
        if m:
            return m.group(1), "hashes"
    marks = list(_MARKER.finditer(final))
    if not marks:
        return None
    seg = final[marks[-1].end():].lstrip(" :：*\n\t")
    seg = re.split(r"\n\s*\n|\n-{3,}|\n#", seg, maxsplit=1)[0][:400].strip()
    if not seg:
        return None
    bold = [b for b in re.findall(r"\*\*(.+?)\*\*", seg) if re.search(r"\d", b)]
    maths = [next(g for g in m.groups() if g) for m in _MATH_SPAN.finditer(seg)]
    maths = [x for x in maths if re.search(r"\d", x)]
    for found in (bold, maths):
        vals = _distinct_values(found)
        if len(vals) == 1:
            return vals[0], "marked"
        if len(vals) > 1:
            return None, "several"
    plain = seg.replace("**", "").strip().rstrip(".")
    return (plain, "marked") if sci_quantity(plain) else None


def _final_candidate(solution_str: str):
    """(the answer's final value text, how it was found): the single distinct \\boxed{} value; else a closing
    "answer is ..." line; else a marked answer (_marked: "#### 3", the paragraph after "**Final Answer:**").
    (None, "several") when different values are given, (None, "none") without a final answer."""
    final = _final_answer_text(solution_str)
    boxed = [b for b in _boxed_all(final) if b.strip()]
    if boxed:
        if len(_distinct_values(boxed)) > 1:
            return None, "several"
        return boxed[-1], "boxed"
    m = re.search(r"(?:final answer|the answer)\s*(?:is|:|=)\s*:?\s*([^\n]{1,80}?)\s*\.?\s*$", final.strip(), re.I)
    if m and sci_quantity(m.group(1)):
        return m.group(1), "line"
    got = _marked(final)
    if got:
        return got
    return (m.group(1), "line") if m else (None, "none")


def compare_quantities(ans: dict, ref: dict, kw: dict) -> dict:
    """{"ok", "rel_err" (in the reference's unit), "unit": same | converted | missing | ref_none | unknown | mismatch,
    "value_match" (the numbers agree, whatever the units say)}."""
    rv, av = ref["value"], ans["value"]
    unit = "unknown"
    cands = [av]
    if not ans["unit"]:
        unit = "missing"
        if ref["parsed"] and not any(ref["parsed"][1]) and ref["parsed"][0] not in (0, 1):   # 0.37 for 37%
            cands.append(av / ref["parsed"][0])
    elif not ref["unit"]:
        unit = "ref_none"
        if ans["parsed"] and not any(ans["parsed"][1]):   # 45% for 0.45
            cands.append(av * ans["parsed"][0])
    elif ref["parsed"] and ans["parsed"]:
        (fr, dr, orf), (fa, da, oa) = ref["parsed"], ans["parsed"]
        if dr == da:
            unit = "same" if _sci_clean(ans["unit"]) == _sci_clean(ref["unit"]) or (fa == fr and oa == orf) else "converted"
            cands = [((av * fa + oa) - orf) / fr]
        else:
            unit = "mismatch"
    mode = kw.get("units", "convert")
    tol = float(kw.get("rel_tol", 0.02))

    def err(x):
        return abs(x - rv) / abs(rv) if rv else abs(x)

    best = min(cands, key=err)
    e = err(best)
    round_ok = False
    if kw.get("round_tol", True) and ref.get("half_ulp"):
        allow = min(ref["half_ulp"] * 1.0001, float(kw.get("max_round_tol", 0.05)) * abs(rv))
        round_ok = abs(best - rv) <= allow
    within = e <= tol or round_ok
    value_match = within or err(av) <= tol
    if mode == "ignore":
        ok = err(av) <= tol or (kw.get("round_tol", True) and ref.get("half_ulp") and abs(av - rv) <= min(
            ref["half_ulp"] * 1.0001, float(kw.get("max_round_tol", 0.05)) * abs(rv)))
        return {"ok": bool(ok), "rel_err": err(av), "unit": unit, "value_match": bool(ok)}
    ok = within and unit != "mismatch" and not (mode == "strict" and unit in ("missing", "unknown") and ref["parsed"]
                                                 and any(ref["parsed"][1]))
    return {"ok": bool(ok), "rel_err": e, "unit": unit, "value_match": bool(value_match)}


def science_details(solution_str: str, ground_truth: str, kwargs: dict | None = None) -> dict:
    """score_science with the reasons: {"score", "science": {"how", "kind", "rel_err", "unit", "near_miss", "answer"}}.
    near_miss: a wrong answer whose number is within 5x the tolerance, or right in a unit of other dimensions: a
    reward too strict for the problem? (the audit counts them)."""
    kw = dict(SCIENCE_DEFAULTS, **(kwargs or {}))
    ref = sci_quantity(ground_truth)
    cand, how = _final_candidate(solution_str)
    info = {"how": how, "kind": "quantity" if ref else "math"}
    if ref is None:   # an expression: math-verify, as for math problems
        score = score_math(solution_str, ground_truth)
        info["answer"] = (cand or "")[:80]
        return {"score": float(score), "science": info}
    if cand is None:
        return {"score": 0.0, "science": info}
    info["answer"] = cand[:80]
    ans = sci_quantity(cand)
    if ans is None:
        info["unit"] = "unparsed"
        return {"score": 0.0, "science": info}
    c = compare_quantities(ans, ref, kw)
    info.update(rel_err=round(c["rel_err"], 6) if c["rel_err"] == c["rel_err"] else None, unit=c["unit"])
    if not c["ok"] and (c["value_match"] or c["rel_err"] <= 5 * float(kw["rel_tol"])):
        info["near_miss"] = True
    return {"score": float(c["ok"]), "science": info}


def score_science(solution_str: str, ground_truth: str, kwargs: dict | None = None) -> float:
    """1 if the final answer (single boxed value) is the reference's number within rel_tol after converting units;
    references that are not numbers are scored by score_math. Settings (extra_info.verifier_kwargs): rel_tol (0.02),
    round_tol (accept what rounds to the reference at its own precision, at most max_round_tol, 0.05), units
    (convert: an answer in other units of the same kind is converted, one of another kind scores 0, one without a
    unit is read in the reference's unit; ignore: numbers only; strict: a unit is required)."""
    return science_details(solution_str, ground_truth, kwargs)["score"]


def mcqa_choice(solution_str: str, kwargs: dict) -> str | None:
    """The letter an answer picked (the last match of the row's output_regex), upper case; None without one."""
    matches = re.findall(kwargs["output_regex"], _final_answer_text(solution_str))
    if not matches:
        return None
    last = matches[-1]
    if isinstance(last, tuple):
        last = next((x for x in last if x), "")
    return last.strip().upper() or None


_CODE_RUNNER = None


def _runner():
    """grpo/code_runner.py, loaded from next to this file (copy both when the reward moves to another repo)."""
    global _CODE_RUNNER
    if _CODE_RUNNER is None:
        import importlib.util
        import sys
        from pathlib import Path

        path = Path(__file__).with_name("code_runner.py")
        if not path.exists():
            raise FileNotFoundError(f"{path}: the code verifier needs code_runner.py next to the reward file")
        spec = importlib.util.spec_from_file_location("curate_code_runner", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["curate_code_runner"] = module
        spec.loader.exec_module(module)
        _CODE_RUNNER = module
    return _CODE_RUNNER


# Settings of the code verifier that a row may set in extra_info["verifier_kwargs"] (the curation writes the
# campaign's `code:` settings there, so training runs exactly the checks the data was measured with).
CODE_SETTINGS = ("language", "time_limit", "time_factor", "min_time", "max_time", "total_time", "memory_mb",
                 "output_mb", "cap", "score_with", "float_tol")


def run_code(solution_str: str, ground_truth: str, kwargs: dict | None = None, partial_credit: bool = False) -> dict:
    """The code verifier's full result (code_runner.run): score, failure reason, tests passed, pass_cap/pass_all."""
    settings = {k: v for k, v in (kwargs or {}).items() if k in CODE_SETTINGS}
    if "CODE_REWARD_MEMORY_GB" in os.environ:
        settings.setdefault("memory_mb", int(float(os.environ["CODE_REWARD_MEMORY_GB"]) * 1024))
    if partial_credit:
        settings["stop_on_fail"] = False
    return _runner().run(_final_answer_text(solution_str), ground_truth, **settings)


def score_code(solution_str: str, ground_truth: str, partial_credit: bool = False, kwargs: dict | None = None) -> float:
    """1 if the program passes every test (or, with score_with: cap, the `cap` tests with the longest inputs),
    else 0. partial_credit=True: the share of tests passed instead (the original oellm_grpo behaviour, which in
    base12 mostly paid wrong programs for trivial tests; switch on per run with
    +reward.custom_reward_function.reward_kwargs.code_partial_credit=true).

    Programs run as separate processes with time, memory and output limits (grpo/code_runner.py); this replaces
    verl's prime_code, whose whole test run had 11 s however many tests a problem has, so correct programs on
    problems with many tests scored 0."""
    r = run_code(solution_str, ground_truth, kwargs, partial_credit)
    if partial_credit:
        return r["n_passed"] / max(r["n_tests"], 1)
    return float(r["score"])


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def score_json_schema(solution_str: str, ground_truth: str) -> float:
    import jsonschema

    text = _final_answer_text(solution_str).strip()
    fenced = _JSON_FENCE.findall(text)
    candidate = fenced[-1] if fenced else text
    try:
        jsonschema.validate(json.loads(candidate), json.loads(ground_truth))
    except (json.JSONDecodeError, jsonschema.ValidationError):
        return 0.0
    return 1.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    code_partial_credit: bool = False,
    **_: Any,
) -> float:
    if extra_info is None:
        raise ValueError(f"{data_source}: extra_info with a `verifier` key is required")
    verifier = extra_info["verifier"]
    kwargs = json.loads(extra_info.get("verifier_kwargs") or "{}")
    if verifier == "math":
        return score_math(solution_str, ground_truth)
    if verifier == "gsm8k":
        return score_gsm8k(solution_str, ground_truth)
    if verifier == "mcqa":
        return score_mcqa(solution_str, ground_truth, kwargs)
    if verifier == "science":
        return score_science(solution_str, ground_truth, kwargs)
    if verifier == "code":
        return score_code(solution_str, ground_truth, partial_credit=code_partial_credit, kwargs=kwargs)
    if verifier == "json_schema":
        return score_json_schema(solution_str, ground_truth)
    raise NotImplementedError(f"{data_source}: no checker for verifier {verifier!r}")


def score_details(data_source: str, solution_str: str, ground_truth: str, extra_info: dict[str, Any] | None = None) -> dict:
    """compute_score's result with what the curation's audit needs: {"score": ...}, plus for code the runner's
    failure reason, tests run and passed, and pass_cap / pass_all (both from one run); for science how the answer was
    read (boxed or not, relative error, units); for multiple choice the letter picked. Not used in training."""
    verifier = (extra_info or {}).get("verifier")
    if verifier == "science":
        return science_details(solution_str, ground_truth, json.loads(extra_info.get("verifier_kwargs") or "{}"))
    if verifier == "mcqa":
        kwargs = json.loads(extra_info.get("verifier_kwargs") or "{}")
        return {"score": score_mcqa(solution_str, ground_truth, kwargs),
                "mcqa": {"choice": mcqa_choice(solution_str, kwargs)}}
    if verifier == "code":
        kwargs = json.loads(extra_info.get("verifier_kwargs") or "{}")
        r = run_code(solution_str, ground_truth, kwargs)
        keep = ("fail", "kind", "n_tests", "n_run", "n_passed", "pass_cap", "pass_all", "cap", "secs", "near_miss",
                "fail_beyond_cap")
        return {"score": float(r["score"]), "code": {k: r.get(k) for k in keep if r.get(k) is not None},
                "code_detail": (r.get("detail") or "")[:300]}
    return {"score": float(compute_score(data_source, solution_str, ground_truth, extra_info))}
