"""Statements without what a dataset wraps around them, and near-duplicate pairs among them.

Used by the pool's dedup (code candidates compare their canonical statement, not the prompt), by the selection
(select.exclude_near_copies: no near copy of a held-out problem in training or the random baseline) and by
tools/check_code_selection.py.

PrimeIntellect's code problems (DeepCoder's primeintellect subset) wrap the statement in their own instruction:
    Solve the following coding problem using the programming language python:\\n\\n<statement>
    ...The input will be given via stdin and the output should be printed to stdout by your code.
    Now solve the problem by providing the code.        (or: Now solve the problem and return the code.)
and function problems add their starter code ("Write your solution by modifying this code: ```python ...```
Your solution should implemented in the function "f". The inputs will be passed to it and it should return the
correct solution."). strip_source_wrapper removes only the exact instruction sentences (prompts keep the starter
code); canonical() also drops the starter part and math markup, for comparisons only.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .common import norm_text

WRAP_HEAD = re.compile(r"^\s*Solve the following coding problem using the programming language python:\s*")
WRAP_TAILS = ("The input will be given via stdin and the output should be printed to stdout by your code.",
              "Now solve the problem by providing the code.",
              "Now solve the problem and return the code.")
STARTER = re.compile(r"Write your solution by modifying this code:\s*```.*?```", re.S)
FN_NOTE = re.compile(r'Your solution should implemented in the function "[^"]*"\. The inputs will be passed to it and '
                     r"it should return the correct solution\.")
SHINGLE, MAX_DOCS, JACCARD = 6, 30, 0.6


def wrapped(text: str) -> bool:
    return bool(WRAP_HEAD.match(text))


def strip_source_wrapper(text: str) -> str:
    """A statement without PrimeIntellect's own instruction; any other text is returned unchanged."""
    if not wrapped(text):
        return text
    text = WRAP_HEAD.sub("", text)
    changed = True
    while changed:
        changed = False
        s = text.rstrip()
        for t in WRAP_TAILS:
            if s.endswith(t):
                text, changed = s[: -len(t)], True
    return text.strip()


def canonical(text: str) -> str:
    """For comparing statements across datasets: no wrapper, no starter code, no math markup, normalized."""
    text = strip_source_wrapper(text)
    text = FN_NOTE.sub(" ", STARTER.sub(" ", text))
    return norm_text(text.replace("$", " ").replace("\\", " "))


def statement_of(content: str, instructions: list[str]) -> str:
    """The problem statement inside a pool row's prompt: without our instruction (longest match first) and the
    starter code / function name the pipeline appends."""
    for i in instructions:
        if i and content.startswith(i):
            content = content[len(i):]
            break
    return re.split(r"\n\n(?:Starter code:|Write your solution as a function named )", content)[0].strip()


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", canonical(text).lower())


def near_pairs(docs: dict[str, list[str]], jaccard: float = JACCARD) -> dict[tuple[str, str], float]:
    """Pairs of documents (id -> tokens) with Jaccard >= jaccard on word shingles, leaving out shingles found in
    more than MAX_DOCS documents (shared boilerplate) on both sides of the ratio. Identical token lists count."""
    sh = {u: {hash(tuple(t[i:i + SHINGLE])) for i in range(max(1, len(t) - SHINGLE + 1))} for u, t in docs.items()}
    index = defaultdict(list)
    for u, s in sh.items():
        for h in s:
            index[h].append(u)
    common = {h for h, us in index.items() if len(us) > MAX_DOCS}
    own = {u: s - common for u, s in sh.items()}
    shared = Counter()
    for us in index.values():
        if 1 < len(us) <= MAX_DOCS:
            for i in range(len(us)):
                for j in range(i + 1, len(us)):
                    shared[tuple(sorted((us[i], us[j])))] += 1
    out = {}
    for (a, b), n in shared.items():
        jac = n / max(1, len(own[a]) + len(own[b]) - n)
        if jac >= jaccard:
            out[a, b] = jac
    groups = defaultdict(list)
    for u, t in docs.items():
        groups[" ".join(t)].append(u)
    for g in groups.values():
        for u in g[1:]:
            out[tuple(sorted((g[0], u)))] = 1.0
    return out


def partners(pairs: dict[tuple[str, str], float]) -> dict[str, set[str]]:
    out = defaultdict(set)
    for a, b in pairs:
        out[a].add(b)
        out[b].add(a)
    return out
