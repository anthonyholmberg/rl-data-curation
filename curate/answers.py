"""Reference answers: what kind of answer each is, and whether the reward can check it.

answer_type() sorts a reference into a type; config answers.allowed_types says which types stay.
audit_reference() checks a reference against the actual reward (grpo/reward.py), before any GPU time:
  - round trip: the reference itself, boxed, must score 1. INTELLECT-3 had references that no answer
    could match (status "unscoreable");
  - math-verify must parse the reference into a value (status "unparseable"). The reward falls back to an
    exact text match, so a reference it can't parse still passes the round trip, but then only answers that
    copy it character for character score: "0.5" for "\\frac{1}{2}" would not;
  - a wrong answer (the reference changed, e.g. +1) and a non-answer must score 0 (status "too_lenient").
"""
from __future__ import annotations

import re

_TEXT_WRAP = re.compile(r"\\(?:text|textbf|mathrm|mbox|textit)\{([^{}]*)\}")
_NUM = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_LATEX_OK = {"sqrt", "frac", "dfrac", "tfrac", "pi", "cdot", "times", "circ", "infty", "log", "ln", "sin", "cos",
             "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "exp", "left", "right", "pm", "mp", "le",
             "ge", "leq", "geq", "lt", "gt", "neq", "cup", "cap", "in", "mathbb", "binom", "choose", "theta",
             "alpha", "beta", "gamma", "lambda", "mu", "sigma", "omega", "phi", "varphi", "e", "operatorname",
             "displaystyle", "approx", "degree", "prime", "dots", "ldots", "cdots", "overline", "mid", "sum",
             "prod", "int", "lfloor", "rfloor", "lceil", "rceil", "%"}
_FUNCS = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "arcsin", "arccos", "arctan", "max", "min",
          "gcd", "lcm", "mod", "deg"}
_UNIT_WORDS = {"cm", "m", "km", "mm", "kg", "g", "mg", "s", "sec", "seconds", "minutes", "min", "hours", "hour",
               "h", "days", "day", "dollars", "dollar", "cents", "degrees", "degree", "units", "unit", "meters",
               "feet", "ft", "inches", "in", "miles", "yards", "liters", "l", "ml", "pounds", "lbs", "years",
               "sq", "square", "cubic", "km/h", "mph", "m/s", "percent", "yuan", "euros", "people", "students"}


def clean_reference(ans: str) -> str:
    """A reference answer without wrappers that don't belong to the answer (DeepScaleR has many):
    $...$, $$...$$, \\[...\\], \\(...\\), an outer \\boxed{...}, trailing punctuation, and "k = " before a plain
    number ("\\[ k = 86 \\]" -> "86", "$\\boxed{ \\frac{1}{667}} .$" -> "\\frac{1}{667}"). Left alone: "\\$1,250"
    (a dollar amount), "y = 2x + 1" (an equation is the answer)."""
    s = ans.strip()
    while True:
        before = s
        s = re.sub(r"[\s.,;]+$", "", s.strip())
        if len(s) > 4 and s.startswith("$$") and s.endswith("$$"):
            s = s[2:-2]
        elif len(s) > 2 and s.startswith("$") and s.endswith("$") and s.count("$") == 2:
            s = s[1:-1]
        elif s.startswith("\\[") and s.endswith("\\]") or s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2]
        elif s.startswith("\\boxed{") and last_boxed(s) == s[7:-1]:
            s = s[7:-1]
        if s == before:
            break
    m = re.fullmatch(rf"[A-Za-z](?:_\{{?\w+\}}?)?\s*=\s*({_NUM}|[-+]?\\[dt]?frac\{{{_NUM}\}}\{{{_NUM}\}})", s.strip())
    return m.group(1) if m else s.strip()


def _top_level_commas(s: str) -> int:
    """Commas outside (), [], {}: "1, 2, 5" has 2, "\\min(m, n)" and "(1, 2)" have none."""
    depth = n = 0
    for ch in s:
        depth += ch in "([{"
        depth -= ch in ")]}"
        n += ch == "," and depth == 0
    return n


def _strip(ans: str) -> str:
    a = ans.strip().strip("$").strip().replace("{,}", ",")   # 1{,}250 -> 1,250
    a = re.sub(r"^\\boxed\{(.*)\}$", r"\1", a, flags=re.S)
    return a.strip().rstrip(".").strip()


def answer_type(ans: str | None, max_chars: int = 60) -> str:
    """One of: empty, proof, multiple_choice, yes_no, long, multi, base_number, integer, decimal, fraction,
    percent, number_unit, closed_form, expression, tuple_or_interval, set, text."""
    if ans is None:
        return "empty"
    a = _strip(str(ans))
    low = _TEXT_WRAP.sub(r"\1", a).strip().lower().strip(".")
    if not a or low in {"notfound", "none", "n/a", "na", "null", "", "-", "unknown"}:
        return "empty"
    if low in {"proof", "see proof", "proven", "q.e.d."} or low.startswith("proof"):
        return "proof"
    if re.fullmatch(r"\(?\s*[A-E]\s*\)?", _TEXT_WRAP.sub(r"\1", a).strip()):   # "B", "(C)"; not "e" (Euler's number)
        return "multiple_choice"
    if re.fullmatch(r"(?:option|choice|answer)\s*\(?[a-e]\)?", low):
        return "multiple_choice"
    if low in {"yes", "no", "true", "false", "correct", "incorrect", "possible", "impossible", "exists",
               "does not exist", "yes.", "no."}:
        return "yes_no"
    if len(a) > max_chars:
        return "long"
    if re.search(r"\\(?:text|mbox)\{\s*(?:or|and)\s*\}|\bor\b|\band\b|;|\\quad|\\text\{,\s*\}", a):
        return "multi"
    lr = re.sub(r"\\(?:left|right|big|Big|bigl|bigr)\b", "", a).strip()
    if re.fullmatch(r"[\(\[][^\(\)\[\]]*,[^\(\)\[\]]*[\)\]](?:\s*\\cup\s*[\(\[][^\(\)\[\]]*,[^\(\)\[\]]*[\)\]])*", lr):
        return "tuple_or_interval"   # (1, 2), [0, \infty), (-\infty, -1/4) \cup (2, \infty)
    if re.search(r"\d_\{?\d+\}?|_\{?\(?(?:two|ten|base)", a):   # 66_7, 1011_{2}: math-verify reads 66_7 as 66
        return "base_number"
    if re.fullmatch(_NUM, a):
        return "decimal" if "." in a else "integer"
    if re.fullmatch(rf"{_NUM}\s*(?:\\%|%)", a) or re.fullmatch(rf"{_NUM}\s*\\text\{{\s*%\s*\}}", a):
        return "percent"
    if re.fullmatch(rf"[-+−]?\\[dt]?frac\{{{_NUM}\}}\{{{_NUM}\}}|{_NUM}\s*/\s*{_NUM}", a):
        return "fraction"
    # number with a unit: "5 \text{ cm}", "90^\circ", "\$1,250", "18 dollars"
    plain = _TEXT_WRAP.sub(r" \1 ", a).replace("\\$", "").replace("$", "").replace("\\,", " ").replace("\\ ", " ")
    plain = re.sub(r"\^\s*\{?\\circ\}?|°", " degrees ", plain).strip()
    m = re.fullmatch(rf"({_NUM})\s*([A-Za-z/²³ .]*)", plain)
    if m and m.group(2).strip() and all(w in _UNIT_WORDS for w in m.group(2).replace(".", " ").lower().split()):
        return "number_unit"
    if m and not m.group(2).strip():
        return "decimal" if "." in m.group(1) else "integer"
    if re.fullmatch(r"\\\{.*\\\}", a) or re.fullmatch(r"\{.*\}", a) and "," in a:
        return "set"
    if re.fullmatch(r"[\(\[].*,.*[\)\]]", a):
        return "tuple_or_interval"
    if re.fullmatch(rf"{_NUM}(?:\s*,\s*{_NUM})+", a) and not re.fullmatch(r"\d{1,3}(?:,\d{3})+", a):
        return "multi"   # "1, 2, 5": several values without brackets
    if _top_level_commas(re.sub(r"\{,\}|(?<=\d),(?=\d{3}\b)", "", a)):
        return "multi"   # commas outside brackets; \min(m, n) and f(x, y) are one answer
    # words: 3+ letters in a row that are not a LaTeX command, a function name or inside \text{} unit
    words = [w for w in re.findall(r"(?<!\\)\b[A-Za-z]{3,}\b", _TEXT_WRAP.sub(r" \1 ", a))
             if w.lower() not in _FUNCS and w.lower() not in _LATEX_OK]
    if words:
        return "text"
    commands = set(re.findall(r"\\([A-Za-z]+)", a))
    letters = re.findall(r"(?<![\\A-Za-z])[A-Za-z](?![A-Za-z])", re.sub(r"\\[A-Za-z]+", " ", a))
    if commands - _LATEX_OK:
        return "expression"
    if [x for x in letters if x not in {"e", "i"}]:
        return "expression"
    return "closed_form"


def _perturb(ref: str, kind: str) -> str | None:
    """A wrong answer close to the reference, for checking that the reward says no."""
    a = _strip(ref)
    if kind in {"integer", "decimal"}:
        num = a.replace(",", "").replace("−", "-")
        try:
            return str(int(num) + 1) if kind == "integer" else str(float(num) + 1)
        except ValueError:
            return None
    if kind == "percent":
        m = re.match(_NUM, a)
        return f"{float(m.group(0).replace(',', '')) + 1}\\%" if m else None
    if kind == "number_unit":
        m = re.search(_NUM, a)
        return a[:m.start()] + str(float(m.group(0).replace(",", "")) + 1) + a[m.end():] if m else None
    if "\\infty" in a:   # \infty + 1 is still \infty: use the other infinity, or 0
        return {"\\infty": "-\\infty", "+\\infty": "-\\infty", "-\\infty": "\\infty"}.get(a.replace(" ", ""), "0")
    if kind in {"fraction", "closed_form", "expression"}:
        return f"{a} + 1"
    return None   # tuples, intervals, sets: no simple wrong answer


def parses(ref: str) -> bool | None:
    """Does math-verify turn the boxed reference into a value? None if math-verify isn't installed.
    Call from the main thread: math-verify's parsing timeout uses signals."""
    try:
        from math_verify import parse
        from math_verify.parser import LatexExtractionConfig
    except ImportError:
        return None
    try:
        return len(parse(f"\\boxed{{{ref}}}", extraction_config=[LatexExtractionConfig()])) >= 2
    except Exception:
        return False


def audit_reference(compute_score, data_source: str, ref: str, extra_info: dict, kind: str) -> tuple[str, str]:
    """(status, detail): status "ok", "unscoreable", "too_lenient" or "error". Safe to call from threads;
    the parse check (parses) is separate because it isn't."""
    try:
        if compute_score(data_source, f"So the final answer is \\boxed{{{ref}}}.", ref, extra_info) < 1:
            return "unscoreable", "the boxed reference scores 0"
        if compute_score(data_source, "I am not sure how to solve this problem.", ref, extra_info) >= 1:
            return "too_lenient", "a non-answer scores 1"
        wrong = _perturb(ref, kind)
        if wrong is not None and compute_score(data_source, f"So the final answer is \\boxed{{{wrong}}}.", ref,
                                               extra_info) >= 1:
            return "too_lenient", f"wrong answer {wrong!r} scores 1"
    except Exception as e:  # a reward crash on a reference: drop it, keep the message
        return "error", f"{type(e).__name__}: {e}"[:200]
    return "ok", ""


# ---- lenient readings of a model answer, for spotting answers the reward may have missed ----

def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def all_boxed(text: str) -> list[str]:
    """Contents of every \\boxed{...} in the text, in order."""
    out, i = [], 0
    while True:
        i = text.find("\\boxed", i)
        if i < 0:
            return out
        j = text.find("{", i)
        if j < 0:
            return out
        depth = 0
        for k in range(j, len(text)):
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            if depth == 0:
                out.append(text[j + 1:k])
                break
        else:
            return out
        i = k + 1


def several_answers(text: str) -> bool:
    """The final part of an answer boxes two or more different values ("1. \\boxed{24}  2. \\boxed{150}")."""
    final = text.rsplit("</think>", 1)[-1]
    return len({loose(b) for b in all_boxed(final)}) >= 2


def last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def loose(s: str) -> str:
    s = _TEXT_WRAP.sub(r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[,;! ]|\\quad|\$|\s+", "", s)
    return s.rstrip(".").lower()


def possible_miss(text: str, ref: str) -> bool:
    """A 0-scored, complete answer whose final answer looks like the reference: the reward may be wrong."""
    final = text.rsplit("</think>", 1)[-1]
    boxed = last_boxed(final)
    if boxed is not None:   # the boxed value is the answer: same text, or the same plain number
        if loose(boxed) == loose(ref):
            return True
        b, r = loose(boxed).replace(",", ""), loose(ref).replace(",", "")
        try:
            return abs(float(b) - float(r)) < 1e-6
        except ValueError:
            return False
    num, ref_num = last_number(final), last_number(ref)
    if num is not None and ref_num is not None and loose(ref) in {ref_num, ref_num + ".0"}:
        try:
            return abs(float(num) - float(ref_num)) < 1e-6
        except ValueError:
            return False
    return False
