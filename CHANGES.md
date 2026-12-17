# Changes

## v3.8 (Dec 2026): from the code_v1 run

Made alongside the science work (v3.3-v3.7) while code_v1 ran on the GB10s, merged here. Nothing changes for
math or science campaigns unless they turn the new options on.

- **`bin/run-campaign`**: a campaign end to end with nobody at the keyboard (overnight runs): the pool if
  missing, stage A, plan-b, stage B, estimate/select/report for the campaign and its `--variant` configs,
  optionally a group-size check (`--c-stage 32`). It waits for each stage's Slurm jobs, resubmits a stage that
  ended incomplete up to `--tries` times, stops with a `STOPPED:` line in its log on any failure, and skips
  finished steps when run again. Covered by tests/simulate_gb10.sh.
- **Stats logs shared over NFS:** tasks on several GB10s append to measure/<stage>/throughput.jsonl and
  runs.jsonl at once, which can garble a line; `status`, `estimate` and `report` crashed on it. Unreadable
  lines are now skipped (one task's speed record lost, nothing else: answers are in separate files).
- **Small stages use every GPU:** a stage with fewer problems than `measure.shard_problems` (a group-size check,
  a stage's remainder) went to one task; it now spreads over the site's concurrent tasks, each with at least
  `measure.min_shard_problems` (50).
- **Code dedup sees through dataset wrappers** (`curate/near_dups.py`): code statements are compared without
  PrimeIntellect's own instruction, starter code and math markup. In code_v1, ~1,040 PrimeIntellect problems
  were TACO problems in that wrapper; after the fix the pool went from 12,790 to 11,973. Problem texts and uids
  don't change, so existing measurements stay valid after a re-pool.
- **`select.exclude_near_copies`** (default off; on in code_v1, code_v1_g16, smoke_code): near copies of
  held-out problems stay out of training and the random baseline (`near_copies_excluded` in
  selection_stats.json). In code_v1, 20% of the G = 8 held-out problems had a twin in training; now none.
- **`tools/check_code_selection.py`**: duplicates the pool's dedup missed (within and across sources, and
  crossing training and held-out files), and PrimeIntellect's own instruction in statements; `--write` puts
  copies of the selection files without it in `<selection>/no_wrapper/`. Tests: tests/test_check_code_selection.py.
- **A pool rebuilt after planning:** `status`, `submit-measure` and `run-campaign` crashed (KeyError) on a stage
  planned before the pool was rebuilt; planned problems the pool no longer has are now skipped.

## v3.7.1 (Dec 2026)

- docs/results/science_v1.md: the science_v1 measurement, selection and fixes.
- **Spread estimator fixed.** It subtracted p(1-p)/n as binomial noise, but that part shrinks with the variance
  of the true pass rates too, so the result was var(p_i)(1 - 1/n) instead of var(p_i): 25% low at 4 answers, 8%
  at 12, and stage A (4) not comparable with smoke (12). Now checked unbiased on simulated beta-binomial problems
  at n = 4, 12 and mixed. science_v1 stage A: wi_chemistry 0.40, wi_physics 0.33, WildSci 0.27 (v3.7 printed
  0.30 / 0.24 / 0.20); smoke values (12 answers) rise about 9%.
- **`select.require_mixed`** (default false; true in science_v1 and so science_v1_g16): only problems with at
  least one right and one wrong answer measured are eligible. Stage B skips problems with every stage A answer
  right, so the top pass-rate bin filled with them: 1183 of the g16 selection's 8000 were 4/4 problems chosen on
  4 answers and the source prior. Bins left short are filled from the others, as before.
- Report and selection_stats.json: what each chosen problem rests on (`12 answers, mixed`, `4 answers, all
  right`, ...) and how many eligible problems were never seen both right and wrong.

## v3.7 (Dec 2026): after the science_v1 measurement

- **Reward fix: a substance after the unit is a label, not part of the unit.** `52.9 g Al` was read as g·A·L,
  `4.0 g H2` as gram-henry², `12 g C` as gram-coulomb, `-890 kJ/mol CH4` as garbage, and `2.5 mol O2` not as a
  quantity at all, so a right answer in plain grams or moles scored 0 (science_v1 report: `53.00 g` against
  `52.9 g Al`, "unit mismatch"). A trailing chemical formula (real element symbols, counts, charge, state such as
  `(aq)`) or `e-` is dropped after a mass, amount, volume, concentration, pressure, molar mass, molar energy or a
  count. A lone symbol that is also a unit (`K`, `C`, `N`) counts as a substance only after a plain amount, so
  `kJ/mol K` stays per kelvin. Subscripts are joined first (`mol O_2`, `H _2 O`).
- Reward fix: `mm Hg`, `mm of Hg`, `in Hg` written apart were read as mm·henry·gram (or as millimetres), `cm H2O`
  was unknown; added cmHg, inHg and water columns (mm/cm/in H2O). `J/g C`, `J/g°C`, `cal/g C` are per degree
  Celsius, not per coulomb.
- `python3 -m curate.diag_units <pool.parquet>`: counts and examples of references these fixes read differently.
- Report: `spread` (and summary.json's `spread`) uses stage A only. Stage B goes to problems picked for being mixed
  in stage A, so pooling A and B made the spread read too low (science_v1: wi_physics 0.23 pooled, 0.31 from stage A).
  The pass-rate tables gain a `pass rate A` column for the same reason.
- Report: says so when stage B measured no problem with 0 right in stage A (the cap was filled by mixed ones).

## v3.6.2 (Dec 2026)

- LaTeX commands whose backslash became a control character when a dataset was written as JSON (`\text` -> tab +
  `ext`, `\times` -> tab + `imes`, `\frac` -> form feed + `rac`, `\beta`, `\rho`, ...) are put back in science
  questions, options and references, and counted (`LaTeX escapes repaired` in the report). Found in the science_v1
  pool: the reference `9.35<tab>ext { lit/s`.

## v3.6 (Dec 2026): after the smoke_science measurement

- docs/results/smoke_science_v1.md: the smoke set's results and the decisions for science_v1.

- **Science answers without a box are read when the model marks them**: `#### 3` on the last line, or the paragraph
  after the last "Final Answer:" / "answer is" (its one bold or math value, or the paragraph if it is a number;
  different values there score 0). In smoke_science 395 complete answers (~20% of the open ones) had no box, most
  "**Final Answer:** It takes Carl **25 seconds** ...". The report shows how answers gave their final answer.
- Reward fix: `1175\pi \text{ inches per minute}` was read as 1175 in an unknown unit; text after a number that holds
  more math (π, √, a backslash command) is no longer taken for a unit, so the value is computed (1175π).
- **Spread** in the science report and summary.json: how much the problems' true pass rates differ (variance of the
  measured rates beyond binomial noise, over p(1-p)); near 0 the selection can't tell problems apart.
- **science_v1** from the smoke results: WebInstruct physics (14k) and chemistry (8k) numbers with units, WildSci
  all_aligned and majority_aligned (6k each). Expressions, biology/engineering, WebInstruct multiple choice and
  OpenScience are kept in the file with `enabled: false`.

## v3.5 (Dec 2026)

- Multiple-choice options whose text runs onto further lines are read whole (v3.4 dropped such questions as having
  no options: OpenScience 48 instead of 19).

## v3.4 (Dec 2026): fixes from the first smoke_science pool

- **Decontamination: no more chance matches.** The 13-gram check hashed n-grams to 32 bits (crc32). With the
  science evaluation sets (~3 million n-grams) about 0.06% of all other n-grams matched by chance, so a long
  problem was flagged ~6% of the time: WildSci 659 of 11,734 questions, mostly "matches" such as a quantum-spin
  question against a history question. Now 64-bit (blake2b): 0 chance matches in 300,000 test n-grams, against 187
  with crc32. **This affects math and code pools too**: a rebuilt pool drops fewer problems as contaminated (real
  overlaps are still caught), so a rebuild of math_v1 or code_v1 won't match the old pool exactly. Frozen pools and
  pools already built are unchanged.
- **WebInstruct's `{eq}...{/eq}` markup** becomes `$...$` in questions and options and is removed from references
  (15 of 45 expression references were unparseable, several because of it).
- **Multiple-choice options in more formats** (WebInstruct: no options found in 2,227 of 5,096 questions): a label
  alone on its line with the text below, labels out of order (a, c, b, d), options in `{eq}` markup across blank
  lines, inline `A) 500nm B)400nm`, a final bullet list. Options parsed from the text are written in the common
  `A. ...` format. References naming several options ("b, c, d", "DF") count as select-several.
- **Reference audit: a reference of 0 is no longer dropped** as too lenient (the wrong value was 0 × 1.15 = 0).
- **WildSci by vote:** `voting_type` has four values (all_aligned 13.6k, majority_aligned 11.7k, majority_divergent
  16.2k, all_divergent 15.3k); smoke_science takes 25 all_aligned and 25 majority_aligned as two sources,
  science_v1 both.
- `summary.json` lists the instructions by kind of problem (`instructions`) instead of the math one only.
- Scaling tables no longer print `-0%`.

## v3.3 (Dec 2026): science problems

Science joins math and code: numbers with units, symbolic answers and multiple choice, curated with the same
stages. Math and code campaigns compute what they did in v3.2. docs/science.md.

### New

- **`science` verifier** (`grpo/reward.py score_science`, pure Python): reads number and unit in the reference and
  the answer's final `\boxed{}` (scientific notation in its many spellings, `a/b`, computed values such as
  `\frac{\sqrt{3}}{2}`, SI and common units, prefixes, words, compound units, °C/°F), converts into the reference's
  unit and accepts a relative error (`rel_tol` 2%, or what rounds to the reference at its own precision, at most 5%);
  units of another kind score 0, a missing unit reads the number in the reference's unit. Symbolic references go to
  math-verify. Settings travel in `extra_info.verifier_kwargs`. `score_details` records how each answer was read
  (relative error, units, near misses); for `mcqa` the letter picked.
- **Science sources** (`curate/science.py`): reference kinds (number_unit, number, number_other_unit, expression;
  formulas, equations, words, several values dropped and counted), `kinds:` per source; multiple choice with the
  options from a column (dict or list, written under the question) or counted in the question text, the reference
  as a letter, an index, the option's text or a solution's `\boxed{}`; checks for missing options, option counts,
  references that aren't options, select-several questions; `science.mc.to_open` turns questions with numeric
  options into open ones; `unit:` for a separate unit column (SciBench); more figure patterns (`<img`, ...).
- **Reference audit for science** (pool, CPU): boxed reference 1, a value off by more than the tolerance and a
  non-answer 0, and a unit check (the reference in SI base units must score 1); multiple choice: right letter 1,
  others 0.
- **Chance correction for multiple choice** (estimate, `science.mc.chance_correction`, on): band, p_band and
  expected mixed groups from the knowledge part q = (p - 1/k)/(1 - 1/k) of the pass rate, so problems the model
  only guesses aren't selected; raw values kept (`mean_raw`, `signal_raw`).
- **Estimate:** science audit per problem (near misses -> `reward_suspect`, answers right at 0.5-10% relative error,
  unit comparisons, missing final answers), letters picked per multiple-choice problem. **Report:** science sections
  (answer kinds and references, pass rates by kind, tolerance, units, the chance correction with position bias and
  agreeing wrong answers), near-miss examples. **summary.json / compare-models:** science metrics, also per kind.
- **Self-check** at the start of every measurement job: science and multiple-choice answers scored right and wrong.
- **Campaigns:** `smoke_science` (300 problems: WebInstruct-verified by answer kind, WildSci 10 options, OpenScience
  4 options; freeze after the first pool), `science_v1` and `science_v1_g16` (first guesses, to be set from the
  smoke results). Decontamination against GPQA, MMLU-Pro, MMLU, SuperGPQA, SciBench, OlympiadBench physics,
  WebInstruct's test split; science test sets (SciBench, MMLU-Pro science) with their own prompts and reward settings.
- Tests: `tests/test_science_pipeline.py` (end to end on made-up datasets in the real formats,
  `tests/science_fixtures.py`); science and multiple-choice cases in `tests/test_reward.py`.

### Changed

- Rows of science problems have `ability: science`. Estimates keep zero counts when stage A and B are added up.
- The report's math-only lines (math instruction, possible misses by text) appear only for math and GSM8K sources.

## v3.2 (Dec 2026): ready for code_v1

- `code_v1` set from the smoke_code results: all tests score, stdio and function problems together (the
  selection weighs them by measured signal), answers up to 8192 tokens (the real runs train with a longer
  context), stage B as math_v1, target 5000 (about half the pool is eligible at G = 8), optional group-size check.
- `code_v1_g16`: the same measurements selected for groups of 16 (CPU only), like math_v1_g16.
- `rescore` prints its progress (code answers take minutes: their programs run again).
- Report settings list the code instructions and test settings of code campaigns.

## v3.1 (Dec 2026): fixes from the first smoke_code run

The first smoke_code measurement of Prelude 9B showed two reward bugs; both are fixed in the scoring, so
`rescore` updates measured answers without new GPU time:

- PrimeIntellect's function tests wrap each expected value in a list (`["A"]` for `"A"`), like TACO, but only TACO
  was unwrapped: 0 of 204 answers right on those problems, most of them correct. Now the converter sets
  `accept_unwrapped` for every format, and rows without it (pools built before) unwrap when every expected value
  is a one-element list.
- An answer whose code block was never closed ran to the end of the answer, explanation included: most of the
  11-18% "syntax errors" were this. An unclosed Python block is now cut to its longest leading part that parses.
- `sortedcontainers` in the GB10 image: LeetCode's import header and many solutions use it (5 LeetCode problems
  were dropped by the reference audit for its lack). The code self-check warns when it is missing.
- Answers' own SyntaxWarnings no longer reach the job log.

## v3 (Dec 2026): code problems

Code joins math: Python problems curated with the same stages, and a reward that runs the answers on tests.
Math campaigns compute exactly what they did in v2 (the v1 regression check still applies).

### New

- **`grpo/code_runner.py`**: runs an answer's code on a problem's tests (stdin/stdout programs, function calls,
  a dataset's own `check(candidate)` asserts) with time, memory and output limits, LiveCodeBench comparison
  rules, the longest tests first, both verdicts in one run (the `cap` longest tests, and all tests), a failure
  reason per answer (wrong_answer, timeout, no_code, ...). Room for more languages: a table of file, compile and
  run commands (stdio works for any language added there). As root, programs run as `nobody` (`CODE_UID`).
- **The reward** (`grpo/reward.py`) uses it for `verifier: code`; each row carries its test settings in
  `extra_info.verifier_kwargs`, so training scores as the measurement did. `score_details` gives the failure
  details the measurement keeps with every answer.
- **Code sources** (`curate/code_tests.py`): tests from TACO/APPS/INTELLECT-3, LiveCodeBench/PrimeIntellect/
  Codeforces and LeetCodeDataset formats; test filters and caps; interactive and checker problems dropped and
  counted; `tests.only` to give each kind its own quota; optional columns a dataset lacks are a note, not an error.
- **Code reward self-check** at the start of every measurement job and in `doctor`: a right and a wrong program
  must score 1 and 0 under the job's user and limits, or the job stops before using the GPU.
- **Reference audit for code** (pool, CPU): trivial programs must fail, the dataset's reference solution must pass,
  known-wrong solutions must fail.
- **Decontamination on statements only** (`decontaminate.statement_only`), without the input/output boilerplate.
- **Instructions by kind of tests** (`code.instructions`), or per source; frozen pools re-render each row with its
  own instruction.
- **Estimate:** code audit per problem (failure reasons, passes on the cap tests and on all tests, near misses,
  runner errors → `reward_error`). **Report:** code sections (tests and references, pass rates by kind of tests,
  the cap experiment, how wrong answers failed). **summary.json / compare-models:** code metrics, also per kind.
- **Campaigns:** `smoke_code` (300 problems: TACO stdio/function, PrimeIntellect, LeetCode; freeze after the first
  pool) and `code_v1` (template for the full campaign). docs/code.md.
- Tests: `tests/test_code_runner.py`, `tests/test_code_pipeline.py` (end to end on made-up datasets).

### Fixed or changed

- `smoke_math`: `max_source_share: 0.5` (two sources; 0.35 left only 70 eligible for a target of 100).
- Log times: the host's time zone is passed into containers, and both the job header and the measurement lines
  show the UTC offset.
- Report: a note that small stages (smoke sets) understate throughput.
- Parquet files keep every row's columns (campaigns mixing math and code rows).
- Leonardo: copy `grpo/code_runner.py` next to the reward (sites/leonardo/README.md).

## v2 (Dec 2026): cluster- and model-agnostic

The pipeline itself (pool, measure, estimate, select, report and the rest) is unchanged in what it computes: the
same measurements give byte-identical estimates and selections, and the same sources give the identical pool
(checked against v1 with `tests/compare_with_v1.py`). What changed is where things live and how jobs are run.

### New

- **Three configs per command:** campaign (`curate/configs/`), model profile (`models/`), site
  (`sites/<site>/`). `bin/curate` is the one entry point on every cluster; `--site` / `site.local`, `--model`.
- **Per-model results:** `data/curation/<campaign>/pool.parquet` is shared; everything measured for a model goes to
  `data/curation/<campaign>/<model>/`. The same campaign for a 30B model sits next to the 9B.
- **Sites:** `gb10` (working, same job behaviour as v1), `local` (no scheduler: tests and single machines),
  `leonardo` and `lumi` (hardware filled in, `TODO` placeholders; the launcher refuses to submit until filled in).
  Runtimes: docker, apptainer, venv. How to port: docs/sites.md.
- **One task = one vLLM instance** of tensor x pipeline parallel GPUs (model profile); several instances share a
  node when they fit. Throughput and time estimates per GPU-hour.
- **Job files:** every submission writes `logs/slurm/<run>/submit.sh` (exactly what was submitted; rerun it to
  resume).
- **`fetch`** (datasets and model on a login node, then offline), **`doctor`** (site health; `--gpu`: a short job
  that loads the model in vLLM), **`compact`**, **`migrate`** (v1 folders to the per-model layout).
- **Reproducible smoke sets:** `freeze` saves a pool with a manifest (sha256, dataset commits); a campaign with
  `frozen_pool:` measures exactly those problems anywhere. `report` also writes `summary.json`;
  **`compare-models`** puts every model measured on a campaign side by side. smoke/README.md.
- **Provenance:** each measurement task appends what it ran with to `measure/<stage>/runs.jsonl` (site, model
  revision, GPUs, vLLM/torch versions, code and reward hashes).
- **Pinned dataset revisions:** `revision:` in a source entry; the source cache records what it was downloaded from
  and refuses a source entry that no longer matches it.
- Each measurement task merges its answer files into one when it ends (clusters with file quotas).
- Tests: `tests/test_sites.py` (configs, launcher per site, frozen pools, merging, migration, compare-models, the
  whole pipeline through bin/curate on the local site), `tests/simulate_gb10.sh` (the GB10 job path with stand-ins
  for docker/sbatch/srun), `tests/compare_with_v1.py` (regression against v1 outputs).

### Moved or renamed (breaking)

| v1 | v2 |
|---|---|
| `cluster/in_container.sh python -m curate <cmd> <cfg>` | `bin/curate <cmd> <cfg>` |
| `bash curate/submit_measure.sh <cfg> <stage>` (`MAX_NODES=`, `TIME=`) | `bin/curate submit-measure <cfg> <stage>` (`--max-tasks`, `--time`) |
| `cluster/*`, `docker/` | `sites/gb10/` (`cluster.env` too: copy it to `sites/gb10/cluster.env`) |
| `curate/submit_comparison.sh`, `grpo/submit.sh`, `grpo/run_grpo.sh` | `sites/gb10/comparison/` |
| `curate/leonardo/submit_comparison.sh`, `docs/leonardo.md` | `sites/leonardo/comparison/`, `sites/leonardo/README.md` |
| `docs/cluster.md` | `sites/gb10/README.md` |
| `cluster/download_model.sh` | `bin/curate fetch <cfg>` |
| campaign `model: /path` | `model: prelude-9b` (models/prelude-9b.yaml); a path still works |
| campaign `measure.gpu_memory`, `attention_backend`, `compile`, `max_num_seqs` | site `vllm:` (model profiles can override) |
| campaign `measure.max_nodes`, `time`, `score_workers` | site `measure.max_tasks`, `time`, `score_workers` |
| `curate/configs/smoke.yaml` (name `smoke`) | `curate/configs/smoke_math.yaml` (name `smoke_math`, frozen pool) |
| `data/curation/<name>/...` | pool in `data/curation/<name>/`, the rest in `data/curation/<name>/<model>/` |
| run names `measure-<config>-<stage>`, `cur-<name>-<run>` | `measure-<name>-<model>-<stage>`, `cur-<name>-<model>-<run>` |

Old campaign configs with the moved keys are refused with a message saying where each key went.

### Fixed

- `smoke.yaml` listed its evaluation sets under `decontaminate.sets`, which was silently ignored (no
  decontamination in the smoke campaign). Now `decontaminate.evalsets`; the old key is refused.

## Checking v2 on the GB10s

Unpack into a new folder next to the running v1 checkout (v1 keeps running untouched).

```bash
cd /shared/anthony && tar xzf rl-data-curation-v2.tar.gz && cd rl-data-curation-v2
echo gb10 > site.local
cp ../rl-data-curation/cluster/cluster.env sites/gb10/cluster.env    # same image and nodes
cp -r ../rl-data-curation/data/source data/source                    # the downloaded datasets (no re-download)
bin/curate doctor                                                    # host + runtime checks (no GPU)
bin/curate run python3 tests/test_curate.py                          # each ends with "0 failure(s)"
bin/curate run python3 tests/test_sites.py
bin/curate run python3 tests/test_reward.py
```

**1. CPU regression on math_v1 (no GPU, minutes):** the same answers must give the same estimates and selection.

```bash
mkdir -p data/curation && cp -r ../rl-data-curation/data/curation/math_v1 data/curation/math_v1
bin/curate migrate curate/configs/math_v1.yaml                       # -> data/curation/math_v1/prelude-9b/
cp -r data/curation/math_v1/prelude-9b data/v1_outputs_math_v1      # v1 outputs (under /shared: the container sees it)
bin/curate estimate curate/configs/math_v1.yaml
bin/curate select curate/configs/math_v1.yaml
bin/curate run python3 tests/compare_with_v1.py data/v1_outputs_math_v1 data/curation/math_v1/prelude-9b
```

Expected: `0 difference(s)`. (The variant `math_v1_g16` can be checked the same way: its folder moves along.)

**2. The GPU path (about one GPU-hour, one node):** jobs, container, vLLM settings, resume.

```bash
C=curate/configs/smoke_math.yaml
bin/curate doctor $C --gpu                   # then: cat logs/slurm/doctor-gb10-prelude-9b/*.out
bin/curate pool $C                           # builds the smoke pool (now decontaminated: a few problems fewer than v1's)
bin/curate freeze $C                         # -> smoke/sets/smoke_math_v1.parquet + .json: keep them (commit them)
bin/curate submit-measure $C A --max-tasks 1
bin/curate status $C
bin/curate plan-b $C && bin/curate submit-measure $C B --max-tasks 1
bin/curate estimate $C && bin/curate select $C && bin/curate report $C
```

Expected: the job output in `logs/slurm/measure-smoke_math-prelude-9b-A/` looks like v1's (page cache lines,
container started and removed, the memory log next to it); stage A pass rates per source in the report close to v1's
smoke campaign (DAPO ~0.25, DeepMath ~0.44 per answer; not identical: sampling differs between runs, and the
pool lost the decontaminated problems); "Compute" around v1's ~1,550 tokens/s per GPU. Cancelling a task with
`scancel` and resubmitting should continue where it stopped, as before.

**Optional:** `sudo mkdir -p /shared && bash tests/simulate_gb10.sh` runs the GB10 job path with stand-ins for
docker/sbatch/srun on any machine (it is how the job path was tested before delivery).
