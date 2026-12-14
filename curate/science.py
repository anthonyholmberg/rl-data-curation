"""Science problems: open answers (verifier `science`) and multiple choice (verifier `mcqa`).

Open answers are mostly a number with a unit (WebInstruct-verified: "8.4 x 10-2 M", "48 degrees Celcius"); the
reward (grpo/reward.py score_science) reads number and unit on both sides, converts, and allows a relative error.
Each reference gets a kind (answer_kind):

    number_unit        a number with a unit the reward knows        "3.2 m/s", "1.82e-2 (M.s)^-1"
    number             a number without a unit                      "7.1", "2.679 x 10²³", "\\frac{\\sqrt{3}}{2}"
    number_other_unit  a number with words the reward doesn't know  "1.70 * 10^26 water molecules" (numbers only)
    expression         not a number; math-verify decides            "-7i -j", "27\\pi/2 x"
    formula, equation, text, multi, yes_no, multiple_choice, long, empty, ...: dropped (science.kinds)

Multiple choice: the options come from a column (`options:`, a dict {A: text, ...} or a list) or from the question
text (parse_options: "A: ...", "(a) ...", "B) ..." lines, a label alone on its line, inline "(a) ... (b) ...", a
final bullet list); either way they are written under the question stem in one format ("A. ..."). The reference is a letter (`answer:`; `answer_from: boxed` reads it from a solution's last \\boxed{}),
or an option's text. Dropped and counted: no options found (mc_no_options), too few or too many
(mc_options_count), the reference not among the options (mc_answer_not_option), questions or references asking
for several options (mc_multi_select). WebInstruct's {eq}...{/eq} markup becomes $...$ (clean_markup). With science.mc.to_open, a question whose options are all numbers becomes an open one.

Source settings (all optional): `options:` (column), `unit:` (a column with the reference's unit, appended to it,
as in SciBench: "4.5" and "$10^{-19} \\mathrm{J}$" -> "4.5 \\times 10^{-19} \\mathrm{J}"), `kinds:` (open-answer kinds
kept), `science:` (overrides of the campaign's science settings, e.g. {rel_tol: 0.05} or {mc: {to_open: true}}).
"""
from __future__ import annotations

import copy
import json
import re

OPEN_KINDS = ("number_unit", "number", "number_other_unit", "expression")
REWARD_KEYS = ("rel_tol", "round_tol", "max_round_tol", "units")
_EQUATION = re.compile(r"→|⟶|⇌|<=>|<->|->|=>|\\(?:rightarrow|longrightarrow|to|rightleftharpoons)\b|\brarr\b|-->|--\w+-->")
_FORMULA = re.compile(r"(?:\[?\(?(?:[A-Z][a-z]?(?:_?\{?\d+\}?)?)+\)?(?:_?\{?\d+\}?)?\]?)+(?:\^?\{?\d*[+-]\}?)?(?:\s*\((?:aq|s|l|g)\))?")
_MULTI_SELECT = re.compile(r"select all|choose all|all that apply|more than one (?:answer|option|choice)|"
                           r"(?:select|choose|pick|identify) (?:the )?(?:two|three|four|2|3|4)\b|which two\b|which three\b",
                           re.I)
_POINTS_AT_OPTIONS = re.compile(r"\b(?:following|below|above|listed|these|options?|choices?|statements?|"
                                r"alternatives?|none of|all of)\b", re.I)
_OPTION_LINE = re.compile(r"^\s*(?:\(([A-Ja-j])\)|([A-Ja-j])\s*[).:])\s*(\S.*?)\s*$")
_INLINE_OPTION = re.compile(r"\(([A-Ja-j])\)\s*")
LETTERS = "ABCDEFGHIJ"


def settings(cfg_science: dict, spec: dict) -> dict:
    """The campaign's science settings with the source's `science:` overrides (mc merged key by key)."""
    out = copy.deepcopy(cfg_science)
    own = spec.get("science") or {}
    for k, v in own.items():
        if k == "mc" and isinstance(v, dict):
            out["mc"] = dict(out["mc"], **v)
        else:
            out[k] = v
    return out


def reward_kwargs(sci: dict, verifier: str, k: int | None = None) -> dict:
    """extra_info.verifier_kwargs of a row: what the reward needs to score it as the measurement did."""
    if verifier == "mcqa":
        return {"output_regex": sci["mc"]["output_regex"], "options": int(k or 0)}
    return {key: sci[key] for key in REWARD_KEYS if key in sci}


def _reward():
    from .common import load_reward_module

    return load_reward_module()


_ELECTRON_CONFIG = re.compile(r"\[(?:He|Ne|Ar|Kr|Xe|Rn)\]|\b\d[spdf]\s*\^?\s*\{?\d")


def _is_formula(x: str) -> bool:
    return (len(x) >= 2 and bool(_FORMULA.fullmatch(x)) and bool(re.search(r"[A-Z]", x))
            and bool(re.search(r"\d|[A-Z][a-z]?[A-Z]|\)|[a-z]", x) or len(re.findall(r"[A-Z]", x)) >= 2))


def answer_kind(ref: str, max_chars: int = 60) -> str:
    """The kind of a reference answer (module docstring)."""
    from .answers import answer_type

    s = str(ref or "").strip()
    if not s:
        return "empty"
    if _EQUATION.search(s):
        return "equation"
    plain = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", s).replace("$", "").strip()
    if re.fullmatch(r"[A-Za-z]", plain):
        return "multiple_choice" if plain.upper() in LETTERS else "text"
    if _ELECTRON_CONFIG.search(plain):
        return "text"
    if _is_formula(plain):
        return "formula"
    parts = [x.strip() for x in re.split(r"[<>=,;+]|\\[lg]eq?\b|\\gt\b|\\lt\b", plain) if x.strip()]
    if parts and any(_is_formula(x) for x in parts) and all(_is_formula(x) or re.fullmatch(r"[\d.\s]*", x) for x in parts):
        return "formula"      # CaF2, C5H10, Ni(OH)2, NH_3 > NH_4NO_3: math-verify would read products of variables
    q = _reward().sci_quantity(s)
    if q is not None:
        if not q["unit"]:
            return "number"
        return "number_unit" if q["parsed"] is not None else "number_other_unit"
    t = answer_type(s, max_chars)
    if t in ("expression", "closed_form", "fraction", "tuple_or_interval", "set", "integer", "decimal", "percent",
             "number_unit"):
        return "expression"
    return t


# ---- multiple choice ----

_EQ = re.compile(r"\{eq\}(.*?)\{/eq\}", re.S)
# LaTeX commands whose backslash became a control character when the data was written as JSON without escaping it:
# "\text" -> tab + "ext", "\frac" -> form feed + "rac", "\beta" -> backspace + "eta", "\rho" -> CR + "ho"
_BROKEN_ESCAPES = re.compile(
    "\t(?=ext|imes|heta|au\\b|ilde|frac|o\\b|riangle)"
    "|\x0c(?=rac|orall)"
    "|\x08(?=eta|ar\\b|egin|oxed|inom|f\\b|igl|igr|ullet)"
    "|\r(?=ho\\b|ight|angle|m\\b|ceil|floor)"
    "|\x07(?=lpha|pprox|ngle|st\\b)"
    "|\x0b(?=ec\\b|arphi|arepsilon|dots)")
_ESCAPE_CHAR = {"\t": "t", "\x0c": "f", "\x08": "b", "\r": "r", "\x07": "a", "\x0b": "v"}


def repair_escapes(text: str) -> tuple[str, int]:
    """(text, number of repairs): LaTeX commands whose backslash became a control character, put back."""
    n = 0

    def fix(m):
        nonlocal n
        n += 1
        return "\\" + _ESCAPE_CHAR[m.group(0)]

    return _BROKEN_ESCAPES.sub(fix, text), n


def clean_markup(text: str) -> str:
    """WebInstruct's {eq}...{/eq} math markup (from study.com) as $...$ on one line: "radius {eq}R\n\n{/eq}" ->
    "radius $R$". Unpaired tags are removed."""
    if "{eq}" not in text and "{/eq}" not in text:
        return text
    out = _EQ.sub(lambda m: "$" + re.sub(r"\s+", " ", m.group(1)).strip() + "$", text)
    return out.replace("{eq}", "").replace("{/eq}", "")


def _labels_ok(letters: list[str]) -> bool:
    """A, B, C, ... each once, in any order (WebInstruct has lists such as a, c, b, d)."""
    return len(letters) >= 2 and sorted(letters) == list(LETTERS[:len(letters)])


_INLINE_MARK = re.compile(r"\(([A-Ja-j])\)\s*|(?:(?<=\s)|^)([A-Ja-j])\)\s*")
_BULLET = re.compile(r"^\s*(?:[-•*–])\s*(\S.*?)\s*$")


def parse_options(text: str) -> tuple[str, dict | None]:
    """(stem, {letter: option text}) from a question that lists its options. Tried in order:
    - lines "A: ...", "(b) ...", "C) ...", "d. ...", or a label alone on its line with the text on the next one;
      labels A, B, C, ... each once, in any order, the last such block counts;
    - inline "(a) 12 cm (b) 10 cm ..." or "A) 500nm B)400nm ...", in order;
    - a final list of "-" or "•" lines, lettered A, B, C, ... in order.
    The stem is the text before the options. (text, None) if none is found."""
    lines = text.split("\n")
    entries = []                       # (line index, letter, text or None)
    for i, line in enumerate(lines):
        m = _OPTION_LINE.match(line)
        if m:
            entries.append((i, (m.group(1) or m.group(2)).upper(), m.group(3)))
            continue
        m = re.fullmatch(r"\s*\(?([A-Ja-j])\s*[).:]\s*", line)
        if m:                          # "a." alone, the text on the next non-empty line
            entries.append((i, m.group(1).upper(), None))
    blocks, cur = [], []
    for e in entries:                  # a block: option lines, a new "A" starts the next one; up to 3 lines between
        if cur:                        # two options continue the first one's text (or are a label's text)
            gap = [j for j in range(cur[-1][0] + 1, e[0]) if lines[j].strip()]
            if e[1] == "A" or len(gap) > 3:
                blocks.append(cur)
                cur = []
        cur.append(e)
    if cur:
        blocks.append(cur)
    for block in reversed(blocks):
        opts, ok = {}, True
        for k, (i, letter, txt) in enumerate(block):
            if k + 1 < len(block):     # continuation lines up to the next option
                more = [lines[j].strip() for j in range(i + 1, block[k + 1][0]) if lines[j].strip()]
            else:                      # the last option: its label's text line only, no trailing instructions
                more = [] if txt else [x.strip() for x in lines[i + 1:] if x.strip()][:1]
            txt = " ".join([txt] + more if txt else more).strip()
            if not txt or letter in opts or _OPTION_LINE.match(txt):
                ok = False
                break
            opts[letter] = txt
        if ok and _labels_ok(list(opts)):
            return "\n".join(lines[:block[0][0]]).strip(), {k: opts[k] for k in sorted(opts)}
    seq = []
    for m in _INLINE_MARK.finditer(text):   # inline: (a) ... (b) ...  /  A) ... B) ...
        letter = (m.group(1) or m.group(2)).upper()
        if letter == "A":
            seq = [m]
        elif seq and len(seq) < len(LETTERS) and letter == LETTERS[len(seq)]:
            seq.append(m)
    if len(seq) >= 2:
        opts = {}
        for j, m in enumerate(seq):
            end = seq[j + 1].start() if j + 1 < len(seq) else len(text)
            opts[(m.group(1) or m.group(2)).upper()] = text[m.end():end].strip().rstrip(",;").strip()
        if all(opts.values()):
            return text[:seq[0].start()].strip(), opts
    tail = []                          # a final bullet list
    for i in range(len(lines) - 1, -1, -1):
        if not lines[i].strip():
            continue
        m = _BULLET.match(lines[i])
        if not m:
            break
        tail.append((i, m.group(1)))
    if 2 <= len(tail) <= len(LETTERS):
        tail.reverse()
        return "\n".join(lines[:tail[0][0]]).strip(), {LETTERS[k]: t for k, (_, t) in enumerate(tail)}
    return text, None


def _options_from_column(value) -> dict | None:
    """{letter: text} from a dict column ({A: ..., B: ...}, empty ones dropped) or a list column; relabelled
    A, B, C, ... if the kept labels have gaps. None if there's nothing usable."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if isinstance(value, dict):
        items = [(str(k).strip().upper(), v) for k, v in value.items()]
        items = [(k, v) for k, v in sorted(items) if v is not None and str(v).strip()]
    elif isinstance(value, (list, tuple)):
        items = [(LETTERS[i], v) for i, v in enumerate(value[:len(LETTERS)]) if v is not None and str(v).strip()]
    else:
        return None
    return {k: str(v).strip() for k, v in items} or None


def _relabel(opts: dict, letter: str | None) -> tuple[dict, str | None]:
    keys = list(opts)
    if keys == list(LETTERS[:len(keys)]):
        return opts, letter
    mapping = {k: LETTERS[i] for i, k in enumerate(keys)}
    return {mapping[k]: v for k, v in opts.items()}, mapping.get(letter) if letter else None


def render_options(opts: dict, fmt: str) -> str:
    return "\n".join(fmt.format(letter=k, text=v) for k, v in opts.items())


_MULTI_LETTER = re.compile(r"\(?[A-Ja-j]\)?(?:\s*(?:,|;|&|and)?\s*\(?[A-Ja-j]\)?)+")


def _several_letters(answer) -> bool:
    """A reference naming several options: "b, c, d", "DF", "B and C"."""
    s = str(answer or "").strip().rstrip(".")
    return len(re.findall(r"[A-Ja-j]", s)) >= 2 and bool(_MULTI_LETTER.fullmatch(s)) and len(s) <= 20


def _letter(answer, opts: dict) -> str | None:
    """The reference letter: "C", "(c)", "C.", "C: 12 cm", "Option C", an index 2, or the option's own text."""
    if answer is None:
        return None
    if isinstance(answer, int) and not isinstance(answer, bool):
        return LETTERS[answer] if 0 <= answer < len(LETTERS) else None
    s = str(answer).strip()
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s).strip().strip("$").strip()
    m = re.fullmatch(r"(?:option|choice|answer)?\s*:?\s*\(?([A-Ja-j])\)?(?:\s*[.:)]\s*.*)?", s, re.I | re.S)
    if m:
        return m.group(1).upper()
    norm = lambda x: re.sub(r"\s+", " ", str(x)).strip().lower().rstrip(".")
    hits = [k for k, v in opts.items() if norm(v) == norm(s)]
    return hits[0] if len(hits) == 1 else None


def _to_open(stem: str, opts: dict, letter: str) -> str | None:
    """The right option's text as an open reference, if every option is a number (with a unit), the values differ,
    and the question doesn't point at its options; else None."""
    if _POINTS_AT_OPTIONS.search(stem):
        return None
    R = _reward()
    vals = []
    for v in opts.values():
        q = R.sci_quantity(v)
        if q is None:
            return None
        vals.append(q)
    si = [q["value"] * (q["parsed"][0] if q["parsed"] else 1.0) for q in vals]
    if len({round(x, 12) for x in si}) < len(si):
        return None
    return opts[letter]


# ---- candidates ----

def candidates(spec: dict, rows: list[dict], counts: dict) -> list[dict]:
    """Science and multiple-choice candidates of one source (sources.load_source); dropped rows counted in counts
    under the reasons in the module docstring. Needs spec["_science"] (the merged settings, set by the pool)."""
    from .sources import _boxed, _difficulty, get

    sci = spec.get("_science") or {}
    mc = sci.get("mc") or {}
    how = spec.get("answer_from", "field")
    out = []

    def drop(reason):
        counts[reason] = counts.get(reason, 0) + 1

    for r in rows:
        problem = get(r, spec["problem"])
        raw = get(r, spec["answer"])
        if isinstance(raw, list) and len(raw) == 1:
            raw = raw[0]
        if how == "boxed":
            raw = _boxed(None if raw is None else str(raw))
        elif how not in ("field", "letter"):
            raise SystemExit(f"source {spec['name']}: answer_from {how!r} is not supported for science sources "
                             "(field, letter, boxed)")
        if not problem or raw is None or not str(raw).strip():
            drop("no_answer")
            continue
        if spec.get("unit") and spec.get("verifier") != "mcqa":   # the unit in its own column (SciBench)
            unit = str(get(r, spec["unit"]) or "").strip()
            if unit:
                bare = unit.strip("$ ")
                raw = f"{raw} \\times {bare}" if re.match(r"10\s*\^", bare) else f"{raw} {unit}"
        problem, n1 = repair_escapes(str(problem))
        problem = clean_markup(problem).strip()
        n2 = 0
        if isinstance(raw, str):
            raw, n2 = repair_escapes(raw)
            raw = clean_markup(raw)
        if n1 or n2:
            drop("escapes_repaired")   # counted, not dropped
        meta = {m: get(r, m) for m in spec.get("meta", [])}
        base = {"source": spec["name"], "meta": meta, "difficulty_raw": _difficulty(r, spec.get("difficulty") or {})}
        if spec.get("verifier") == "mcqa":
            if spec.get("options"):
                opts = _options_from_column(get(r, spec["options"]))
                stem = problem
            else:
                stem, opts = parse_options(problem)
            if not opts:
                drop("mc_no_options")
                continue
            if _several_letters(raw):
                drop("mc_multi_select")
                continue
            opts = {k: clean_markup(repair_escapes(v)[0]) for k, v in opts.items()}
            letter = _letter(raw, opts)
            opts, letter = _relabel(opts, letter)
            k = len(opts)
            if not int(mc.get("min_options", 2)) <= k <= int(mc.get("max_options", 10)):
                drop("mc_options_count")
                continue
            if letter not in opts:
                drop("mc_answer_not_option")
                continue
            if _MULTI_SELECT.search(stem):
                drop("mc_multi_select")
                continue
            if mc.get("to_open"):
                ref = _to_open(stem, opts, letter)
                if ref is not None:
                    out.append(dict(base, problem=stem, statement=stem, answer=ref, verifier="science",
                                    _kind="mc_open", _kwargs=reward_kwargs(sci, "science"),
                                    meta=dict(meta, from_mc=k)))
                    continue
            text = stem + "\n\n" + render_options(opts, mc.get("option_format", "{letter}. {text}"))   # one format for all
            out.append(dict(base, problem=text, statement=stem, answer=letter, verifier="mcqa", _kind=f"mc{k}",
                            _kwargs=reward_kwargs(sci, "mcqa", k), meta=dict(meta, options=k, answer_letter=letter)))
        else:
            from .answers import clean_reference

            ref = clean_reference(str(raw))
            out.append(dict(base, problem=problem, statement=problem, answer=ref, verifier="science",
                            _kind=answer_kind(ref), _kwargs=reward_kwargs(sci, "science")))
    counts.setdefault("no_answer", 0)
    return out


def kinds_allowed(sci: dict, spec: dict) -> set[str]:
    """Kinds a source keeps: its `kinds:` or the campaign's science.kinds; multiple choice and converted multiple
    choice always (the options checks above decide those)."""
    return set(spec.get("kinds") or sci.get("kinds") or OPEN_KINDS)


# ---- reference audit ----

_SI_ORDER = ("m", "kg", "s", "A", "K", "mol", "cd")


def si_text(q: dict) -> str | None:
    """The quantity in SI base units ("1.6e-19 s A"), for checking that the reward converts; None without a unit."""
    if not q.get("parsed") or not q["unit"]:
        return None
    f, dims, off = q["parsed"]
    if not any(dims):
        return None
    unit = " ".join(f"{u}^{int(d) if float(d).is_integer() else d}" if d != 1 else u
                    for u, d in zip(_SI_ORDER, dims) if d)
    return f"{q['value'] * f + off:.12g} {unit}"


def audit(compute_score, c: dict) -> tuple[str, str]:
    """(status, detail) of a reference before any GPU time, with the actual reward:
    science numbers: the boxed reference scores 1 (else unscoreable), a non-answer and a value off by more than the
    tolerance score 0 (else too_lenient); detail unit_ok / unit_fails (the reference converted to SI base units
    scores 1 or not: a check of the converter, the problem is kept) or no_unit.
    science expressions: answers.audit_reference, as for math.
    multiple choice: the right letter boxed scores 1, another letter and a non-answer 0."""
    extra = {"verifier": c["verifier"], "verifier_kwargs": json.dumps(c["_kwargs"], sort_keys=True)}
    src, ref = c["source"], c["answer"]
    try:
        if c["verifier"] == "mcqa":
            k = int(c["_kwargs"].get("options") or 4)
            other = next(x for x in LETTERS[:max(k, 2)] if x != ref)
            if compute_score(src, f"So the answer is \\boxed{{{ref}}}.", ref, extra) < 1:
                return "unscoreable", "the boxed letter scores 0"
            if compute_score(src, f"So the answer is \\boxed{{{other}}}.", ref, extra) >= 1:
                return "too_lenient", f"letter {other} scores 1"
            if compute_score(src, "I am not sure.", ref, extra) >= 1:
                return "too_lenient", "a non-answer scores 1"
            return "ok", ""
        if c.get("answer_type") == "expression":
            from .answers import answer_type, audit_reference

            return audit_reference(compute_score, src, ref, extra, answer_type(ref))
        R = _reward()
        q = R.sci_quantity(ref)
        if q is None:
            return "unscoreable", "not a number the reward can read"
        if compute_score(src, f"So the final answer is \\boxed{{{ref}}}.", ref, extra) < 1:
            return "unscoreable", "the boxed reference scores 0"
        if compute_score(src, "I am not sure how to solve this problem.", ref, extra) >= 1:
            return "too_lenient", "a non-answer scores 1"
        kw = c["_kwargs"]
        factor = 1 + 3 * max(float(kw.get("rel_tol", 0.02)), float(kw.get("max_round_tol", 0.05)))
        wrong_value = q["value"] * factor if q["value"] else 1.0   # a reference of 0: 1 is wrong
        wrong = f"{wrong_value:.6g} {q['unit']}".strip()
        if compute_score(src, f"So the final answer is \\boxed{{{wrong}}}.", ref, extra) >= 1:
            return "too_lenient", f"wrong answer {wrong!r} scores 1"
        si = si_text(q)
        if si is None:
            return "ok", "no_unit"
        ok = compute_score(src, f"So the final answer is \\boxed{{{si}}}.", ref, extra) >= 1
        return "ok", "unit_ok" if ok else "unit_fails"
    except Exception as e:   # a reward crash on a reference: drop it, keep the message
        return "error", f"{type(e).__name__}: {e}"[:200]
