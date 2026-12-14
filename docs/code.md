# Code problems

The pipeline curates code problems the same way as math: stage A/B answers from the model, pass-rate
posteriors, a selection of problems with learning signal. The differences are in the "answer" (a set of tests),
the reward (run the program on them) and the checks around both. Python for now; the pieces are built so that more
languages are configuration, not a rewrite (below).

Files: `grpo/code_runner.py` (runs an answer on tests: the reward, also used in training), `curate/code_tests.py`
(a dataset's tests → the runner's format, test filters, the reference audit), `curate/report_code.py` (the code
sections of report.md), `curate/configs/smoke_code.yaml` and `code_v1.yaml`, `tests/test_code_runner.py`,
`tests/test_code_pipeline.py` (end to end on made-up datasets in each format).

## The tests

Each pool row's `reward_model.ground_truth` is a JSON test set (`curate-tests-v1`):

- **stdio**: `{"input": "...", "output": "..."}` pairs; the program reads stdin, its stdout is compared to the output.
- **function**: arguments and the expected value; the runner calls `fn_name` (a top-level function, or
  `Solution().fn_name` when the answer defines `class Solution`) in one process for all tests, and compares the
  values in the parent process (the program never sees the expected outputs).
- **assert**: the dataset's own `check(candidate)` (LeetCodeDataset), run on the answer's entry point. The result
  of each call must be a plain value (or ListNode/TreeNode), so an object whose `==` always says yes can't pass.

Comparison follows LiveCodeBench: lines compared with trailing whitespace stripped, numbers with a 1e-6 tolerance
when they have a decimal point or exponent. Answers wrong only by letter case or whitespace still score 0 but are
counted as near misses: many on one problem mark it `reward_suspect` (its statement may allow either).

Code is taken from the answer's last fenced block in the target language (or untagged); a block the answer never
closes is cut where the code stops parsing, so an explanation after a forgotten closing fence isn't run as code.
Function tests whose expected values are all wrapped as one-element lists (TACO, PrimeIntellect) also accept the
bare value.

Supported now: problems with fixed expected outputs. Dropped while converting (counted in the funnel): interactive
problems, problems that need a checker program (several right outputs), unreadable tests.

Dataset formats (`tests.format`, usually `auto`): `io_lists` (TACO, APPS, INTELLECT-3: `{inputs, outputs,
fn_name}`), `io_list` (LiveCodeBench, PrimeIntellect, Codeforces: `[{input, output, testtype}]`), `assert`
(LeetCodeDataset). The comments at the top of `curate/code_tests.py` list every source key.

## Filters and the reference audit (pool, CPU)

Per problem: at least `code.min_tests` tests; at most `max_tests` kept (the first `keep_first` as given, usually
the statement's examples, then the longest inputs); at most `max_test_bytes` in total, since the tests travel in
the training rows; dropped if every expected output is the same (one constant answer would pass).

Then the reference audit, one problem at a time on the CPUs:

1. trivial programs that ignore the input (an empty one, one giving back the most common expected output) must
   fail: else `too_lenient`;
2. the dataset's reference solution, if it has one (`gold:`), must pass: else `gold_fails` (broken tests) or
   `gold_timeout` (the time limit is too tight for Python). A reference that doesn't even parse (Python 2 in old
   TACO solutions) says nothing about the tests: the problem stays, counted as "reference unusable";
3. known-wrong solutions (`wrong:`, e.g. Code-Contests' incorrect submissions) must fail: else `wrong_passes`
   (tests too weak to tell).

The report shows how many problems a working reference vouches for and how many had only step 1.

Decontamination for code compares only the narrative part of statements (`decontaminate.statement_only`): the
input/output sections share boilerplate ("The first line contains an integer t ...") that would otherwise make
every problem match some benchmark.

## Limits and the sandbox

Per test: the dataset's time limit × `time_factor` (judges set them for C++), clamped to `min_time`..`max_time`,
or `time_limit` when the dataset has none; a memory limit (address space) and an output limit per process; a
total budget per answer. Each answer runs in a fresh temporary folder with a minimal environment. Tests run
longest input first and stop at the first failure.

When the runner is root (the GB10s' containers), each program runs as an unprivileged user (`CODE_UID`, default
65534 = nobody), so a program can't change the mounted file systems. Elsewhere programs run as you. Neither is a
security sandbox (the network stays reachable); set `CODE_SANDBOX` to a prefix that is one where the cluster has
it, e.g. `bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --unshare-net --die-with-parent`. `CODE_TMP`
moves the temporary folders (as root, every folder above them must be reachable by `CODE_UID`).

## Settings

In a campaign (`code:`; a source's own `code:` overrides them for that source):

```yaml
code:
  language: python
  cap: 15                 # the 15 longest tests: run first, and give the pass_cap verdict
  score_with: all         # the reward: all tests, or "cap"
  min_tests: 1
  max_tests: 50
  keep_first: 5
  max_test_bytes: 1000000
  drop_same_output: true
  time_limit: 6.0         # seconds per test when the dataset has no limit
  time_factor: 3.0        # x the dataset's own limit
  min_time: 2.0
  max_time: 20.0
  total_time: 120.0       # per answer, all tests together
  memory_mb: 4096
  float_tol: 1.0e-6
  audit: {trivial: true, gold: true, wrong: true, max_gold: 1, max_wrong: 3}
  instructions: {stdio: "...", function: "...", assert: "..."}   # the prompt's first lines, by kind of tests
prompt: {max_prompt_tokens: 2048}   # statements with examples are long; the GRPO run's max_prompt_length too
decontaminate: {statement_only: true}
```

The settings the reward needs (`language`, `cap`, `score_with`, the limits) are written into every row
(`extra_info.verifier_kwargs`), so training scores exactly as the measurement did.

## The two open questions, and the smoke set

`curate/configs/smoke_code.yaml` (300 problems: TACO stdio 75, TACO function 75, PrimeIntellect 75, LeetCode 75)
is frozen after its first pool, like smoke_math, and measured for every model. Its report answers:

- **(a) the 15 longest tests or all tests?** Every answer runs the cap tests first, then the rest, so one run
  gives both verdicts (`right_cap`, `right_all` in the estimates). "Code: 15 longest tests or all tests" shows
  the pass rates both ways, how many answers pass the cap but fail a shorter test, and how many problems would
  change between mixed and not. Few such answers: `score_with: cap` is safe and cheaper; many: keep `all`.
- **(b) stdio or function-style problems?** Fixed quotas of each (a dataset listed twice with `tests.only`), and
  "Code: pass rates by kind of tests" compares pass rate, mixed share and expected learning signal per kind, also
  per source where a source has both. `compare-models` has the same per kind ("(tests stdio)" rows), so the answer
  can be checked again for the 30B and 80B models.

Also in the report: how wrong answers failed per source (wrong output, crash, timeout, no code block,
`wrong_language`), which separates "can't solve it" from "doesn't follow the format".

## More languages

The runner's `LANGUAGES` table maps a language to a file name, an optional compile command and a run command
(`{python}`-style placeholders); stdio problems need nothing else, as the C++ entry in the tests shows. Function
and assert problems need a harness per language, so they stay Python-only until one is written. For a language:

1. add its entry to `LANGUAGES` in `grpo/code_runner.py` (and its compiler to the image);
2. a campaign with `code.language: <lang>` and `code.instructions` asking for that language (one campaign per
   language keeps the reports apart; the code block's tag decides, answers in another language score
   `wrong_language`);
3. sources whose tests are language-neutral (stdio) can be reused as they are; references in other languages only
   feed the audit if `gold:` entries carry a language (`{code, language}`) matching it.
