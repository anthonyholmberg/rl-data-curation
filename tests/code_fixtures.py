"""Made-up code datasets in the formats of the real ones, for tests/test_code_pipeline.py:

- stdio.jsonl      TACO / APPS style: {"inputs": [...], "outputs": [...]} as JSON text, reference solutions, a time
                   limit in ms, an interactive flag; plus problems the audit must catch (broken tests, a reference
                   too slow for the limit, a known-wrong solution that passes, an interactive one)
- lcb.parquet      LiveCodeBench / DeepCoder lcbv5 style: [{"input", "output", "testtype": "functional"}] with the
                   function name in a metadata JSON column; and stdin ones
- leetcode.jsonl   LeetCodeDataset style: check(candidate) asserts, entry_point, a prompt starting with imports and
                   helper classes, starter code, a reference completion
- evals.jsonl      an evaluation set: one statement copied from stdio.jsonl, others sharing only its boilerplate
"""
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq

BOILER = ("\n\n-----Input-----\n\nThe first line contains a single integer t (1 <= t <= 10^4) - the number of test cases. "
          "Each of the next t lines contains the integers of one test case separated by spaces.\n\n-----Output-----\n\n"
          "For each test case print one line with the answer.\n\n-----Examples-----\n")

STORIES = ["Alice has a row of boxes and wants to know", "Bob is counting sheep in a field and needs",
           "A robot walks along a corridor and records", "Two friends play a game with a pile of stones and compute",
           "The museum guard checks every room and reports", "A baker arranges cookies on trays and wants",
           "A farmer plants seeds in a long garden and measures", "The librarian sorts books on a shelf and computes",
           "A courier delivers parcels along a street and tracks", "A painter mixes colours on a palette and needs"]


WORDS = ("amber basin cedar delta ember falcon garnet harbor iris juniper kestrel lagoon meadow nectar orchid pepper "
         "quartz raven saffron thistle umber violet willow yarrow zephyr anvil bramble cobalt dune estuary fjord glacier "
         "hazel inlet jasper kelp lantern marble nutmeg obsidian pebble quill reef sable tundra urchin vessel walnut "
         "acorn beacon canyon dormouse egret fennel granite heron ivy jackal kiln lichen mango nettle otter "
         "plume quarry rook sorrel tern upland vole wren yucca zinnia alder bison cinder dahlia elk flint gecko").split()


def flavour(rng: random.Random, n: int = 14) -> str:
    """A run of random words, so that no two made-up statements look like near duplicates."""
    return " ".join(rng.sample(WORDS, n))


def stdio_rows(rng: random.Random) -> list[dict]:
    rows = []
    for k in range(1, 31):
        n_tests = rng.randint(5, 9)
        ins, outs = [], []
        for _ in range(n_tests):
            vals = [rng.randint(-50, 50) for _ in range(rng.randint(1, 12))]
            ins.append(" ".join(map(str, vals)) + "\n")
            outs.append(f"{sum(vals) * k}\n")
        story = STORIES[k % len(STORIES)]
        stmt = (f"{story} {k} times a sum. Print their sum times {k}. "
                f"Story: {flavour(rng)}." + BOILER)
        gold = f"print(sum(map(int, input().split())) * {k})"
        row = {"question": stmt, "input_output": json.dumps({"inputs": ins, "outputs": outs}),
               "solutions": [gold], "time_limit_ms": 1000, "interactive": None, "wrong": [], "level": rng.choice(["EASY", "MEDIUM", "HARD"])}
        if k == 3:   # broken tests: one expected output is wrong, the reference fails
            outs2 = list(outs)
            outs2[0] = "12345\n"
            row["input_output"] = json.dumps({"inputs": ins, "outputs": outs2})
        if k == 4:   # the reference is too slow for the limit
            row["solutions"] = ["import time\ntime.sleep(3)\n" + gold]
        if k == 5:   # a "wrong" submission passes: the tests can't tell it apart (here: it's actually right)
            row["wrong"] = [gold]
        if k == 6:
            row["interactive"] = "Interact with the judge by printing queries."
        if k == 7:   # every expected output the same: guessable
            row["input_output"] = json.dumps({"inputs": ins, "outputs": ["0\n"] * len(ins)})
        if k == 8:   # Python 2 reference: unusable for the audit, the problem stays
            row["solutions"] = [f"print sum(map(int, raw_input().split())) * {k}"]
        rows.append(row)
    return rows


def lcb_rows(rng: random.Random) -> list[dict]:
    rows = []
    for k in range(1, 21):
        if k % 2:   # functional
            tests = []
            for _ in range(rng.randint(4, 8)):
                xs = [rng.randint(0, 99) for _ in range(rng.randint(1, 6))]
                tests.append({"input": json.dumps(xs) + "\n" + json.dumps(k), "output": json.dumps(max(xs) + k),
                              "testtype": "functional"})
            meta = json.dumps({"func_name": "maxPlus"})
            prob = (f"You are given a list of integers nums and an integer k. Story: {flavour(rng)}. "
                    f"Return the largest element of nums plus k. Write the function maxPlus(nums, k).")
            starter = "class Solution:\n    def maxPlus(self, nums: List[int], k: int) -> int:\n        "
        else:
            tests = []
            for _ in range(rng.randint(4, 8)):
                a, b = rng.randint(0, 1000), rng.randint(1, 1000)
                tests.append({"input": f"{a} {b}\n", "output": f"{a % b + k}\n", "testtype": "stdin"})
            meta = json.dumps({})
            prob = f"Read two integers a and b and print a modulo b plus {k}. Story: {flavour(rng)}."
            starter = ""
        rows.append({"problem": prob, "tests": json.dumps(tests), "metadata": meta, "starter_code": starter,
                     "difficulty": rng.choice(["easy", "medium", "hard"])})
    return rows


PRELUDE = ("from typing import *\nfrom collections import *\n\nclass ListNode:\n    def __init__(self, val=0, next=None):\n"
           "        self.val = val\n        self.next = next\n\n")


def leetcode_rows(rng: random.Random) -> list[dict]:
    rows = []
    for k in range(1, 13):
        asserts = []
        for _ in range(rng.randint(3, 6)):
            xs = [rng.randint(-20, 20) for _ in range(rng.randint(1, 8))]
            asserts.append(f"    assert candidate(nums={xs}) == {sorted(xs, reverse=True)[:k] if k <= 3 else sum(xs) * k}")
        body = (f"        return sorted(nums, reverse=True)[:{k}]" if k <= 3 else f"        return sum(nums) * {k}")
        rows.append({
            "problem_description": f"Given an integer array nums, transform it as variant {k} describes. "
                                   f"Story: {flavour(rng)}.",
            "starter_code": "class Solution:\n    def transform(self, nums: List[int]):\n        ",
            "prompt": PRELUDE + "Please write a Python program that solves the following question.\n",
            "entry_point": "Solution().transform",
            "test": "def check(candidate):\n" + "\n".join(asserts) + "\n",
            "completion": "class Solution:\n    def transform(self, nums: List[int]):\n" + body + "\n",
            "difficulty": rng.choice(["Easy", "Medium", "Hard"])})
    return rows


def write(tmp) -> dict:
    rng = random.Random(7)
    st, lc, lt = stdio_rows(rng), lcb_rows(rng), leetcode_rows(rng)
    with open(tmp / "stdio.jsonl", "w") as f:
        for r in st:
            f.write(json.dumps(r) + "\n")
    pq.write_table(pa.Table.from_pylist(lc), tmp / "lcb.parquet")
    with open(tmp / "leetcode.jsonl", "w") as f:
        for r in lt:
            f.write(json.dumps(r) + "\n")
    copied = st[10]["question"]   # contaminated: an eval set holds this statement
    other = [(f"Carol stacks plates in towers. {flavour(rng)}." + BOILER),
             (f"Dave cuts a ribbon into pieces. {flavour(rng)}." + BOILER)]
    with open(tmp / "evals.jsonl", "w") as f:
        for q in [copied] + other:
            f.write(json.dumps({"question": q}) + "\n")
    return {"contaminated": copied}
