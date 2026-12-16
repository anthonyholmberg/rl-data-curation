# Science problems

Science joins math and code with two verifiers in `grpo/reward.py`:

- **`science`**: open answers, mostly a number with a unit. The reward reads number and unit in the reference and in
  the answer's final `\boxed{}`, converts the answer into the reference's unit and accepts a relative error. A
  reference that is not a number (a symbolic expression) goes to math-verify, as for math.
- **`mcqa`**: multiple choice. The letter in the answer's `\boxed{}` against the reference letter (oellm_grpo's
  verifier, unchanged; the regex travels in each row).

Pure Python, no extra files next to the reward: copying `grpo/reward.py` to Leonardo is enough.

## Why a science scorer

Science references are written by hand. From TIGER-Lab/WebInstruct-verified: `8.4 x 10-2 M`, `2.679 x 10²³`,
`1.82e-2 (M.s)^-1`, `48 degrees Celcius`, `5.62 μC` and `1.50 µC` (two different micro signs), `0.099Joule`,
`9824.00 ft-lb`, `566/18 m/s`. math-verify reads none of these: it scores `\boxed{3.2 \text{ m/s}}` against
`3.2 m/s` as 0, and compares numbers by decimal places, so `3.21` against `3.2` is also 0.

`score_science` (`sci_quantity`, `compare_quantities`):

1. **The final answer**: the single distinct `\boxed{}` value after `</think>` (several different values: 0, as for
   math), else a closing "The final answer is ..." line, else a marked one: `#### 3` on the last line, or the
   paragraph after the last "Final Answer:" / "answer is" (its one bold or math value with a number, or the paragraph
   itself if it is a number). In smoke_science ~20% of complete answers were unboxed, most with "**Final Answer:**"
   and the value in bold; math-verify reads unboxed math answers too, so science does the same.
2. **The number**: decimals, thousands separators, `x 10^5`, `× 10^{-5}`, `* 10^26`, `10-2` (sic), superscripts,
   `e-5`, `a/b`, and computed values (`\frac{\sqrt{3}}{2}`, `2\pi \times 10^{-3}`) by a small safe evaluator.
   `v = 3.2 m/s` and `\approx 3.2` count as 3.2.
3. **The unit**: SI units and prefixes (µ/μ/u, Ω, Å, °), common non-SI units (atm, mmHg, cal, eV, L, M, min, h, yr,
   ft, mi, lb, gal, mph, ft-lb, ...), words (joules, meters per second squared, degrees Celsius), products and
   quotients (`J/(mol K)`, `J mol^-1 K^-1`, `(M.s)^-1`, `kg·m²/s`, `m s^-1`), counted things (molecules, atoms:
   dimensionless). `g of NaCl` is grams.
4. **The comparison**, in the reference's unit:
   - same kind of unit: converted (`320 cm/s` for `3.2 m/s`; `298 K` for `25 °C`);
   - no unit in the answer: the number read in the reference's unit (for a dimensionless unit such as % or °,
     also as a plain fraction or in radians: 0.37 for 37%);
   - a unit of another kind (`3.2 s` for `3.2 m/s`): 0;
   - a unit the reward doesn't know, on either side: the numbers compared alone.
   Right if the relative error is at most `rel_tol` (2%), or (`round_tol`) if the answer rounds to the reference at
   the reference's own precision, at most `max_round_tol` (5%): `3.25 N` is right for `3.2 N`, `3.27 N` is not.
   `units: ignore` compares numbers only, `units: strict` needs a unit when the reference has one.

`score_details` adds how the answer was read: boxed or not, relative error, how the units compared, and whether a
wrong answer is a **near miss** (number within 5x the tolerance, or right in a unit of another kind).

What it doesn't do: significant-figure grading, uncertainties (`3.2 ± 0.1`), vectors and several values in one
answer (`2.13 g of NaHCO3 and 7.92 g of Na2CO3`): those references are dropped at the pool.

## Answer kinds (pool)

Each open reference gets a kind (`curate/science.py answer_kind`); `science.kinds` (or a source's `kinds:`) says
which stay:

| kind | example | kept by default |
|---|---|---|
| `number_unit` | `3.2 m/s`, `1.82e-2 (M.s)^-1` | yes |
| `number` | `7.1`, `2.679 x 10²³` | yes |
| `number_other_unit` | `1.70 * 10^26 water molecules` (numbers compared alone) | yes |
| `expression` | `-7i -j`, `v = \sqrt{2gh}` (math-verify) | yes |
| `formula`, `equation` | `CaF2`, `2Fe + 3Cl2 -> 2FeCl3` | no: math-verify reads formulas as products of variables |
| `text`, `multi`, `yes_no`, `multiple_choice`, `long`, `empty` | `face-centered cubic`, two values, an image | no |

The **reference audit** (CPU, with the actual reward) checks every sampled reference: boxed it must score 1, a value
off by more than the tolerance and a non-answer must score 0. A **unit check** also scores the reference rewritten
in SI base units (`1219 cal` as `5100.3 m^2 kg s^-2`): it should score 1; a failure points at a gap in the unit
table (the problem is kept, the report counts them).

Science sources also drop questions that need a picture (`science.figure_patterns`, on top of
`problems.figure_patterns`: `<img`, "the figure below", ...).

## Multiple choice

**Where the options come from.** A column (`options:`, a dict `{A: ..., J: ...}` as in WildSci, or a list as in
MMLU-Pro), written under the question as `A. ...` lines (`science.mc.option_format`); or the question text itself
(`A: ...`, `(b) ...`, `C) ...`, `d. ...` lines, or inline `(a) ... (b) ...`), where they are counted and the text is
kept as written. The reference: a letter (`C`, `(c)`, `Option C`), an index, the option's text, or, with
`answer_from: boxed`, the last `\boxed{}` of a solution (OpenScience's `The answer is ($\boxed{D}$)`).

Dropped and counted: no list of options found, fewer than `min_options` (4) or more than `max_options` (10), a
reference that isn't an option, questions asking for several options ("select all that apply").

**The chance problem.** With k options a model that can't solve a problem still guesses right 1/k of the time, so
the problem looks mixed and gets selected, and GRPO then rewards lucky guesses. A group of 8 pure guesses is mixed
90% of the time with 4 options and 57% with 10. With `science.mc.chance_correction` (on), estimate reads the pass
rate p as knowledge plus guessing, p = q + (1 - q)/k, and the band, `p_band` and the expected mixed share use
q = (p - 1/k)/(1 - 1/k) instead of p. Problems the model only guesses get q ≈ 0 and are not selected; the
uncorrected values stay in `mean_raw` and `signal_raw`. The report shows both, and how many problems would be
eligible either way.

In training, groups of multiple-choice answers are mixed by guessing too, so a comparison run's measured share of
mixed groups is to be read against `signal_raw` (in each selected row's `extra_info.meta`), not the corrected
`signal`.

**Turning numeric options into open questions** (`science.mc.to_open`, per source): when every option is a number
(with a unit), the values differ, and the question doesn't point at its options ("which of the following"), the
options are dropped and the right option's value becomes an open `science` reference (kind `mc_open`). No guessing
left.

## Settings

```yaml
science:
  kinds: [number_unit, number, number_other_unit, expression]   # open-answer kinds kept
  rel_tol: 0.02            # relative error accepted
  round_tol: true          # also accept what rounds to the reference at its own precision ...
  max_round_tol: 0.05      # ... up to this relative error
  units: convert           # convert | ignore | strict
  instructions:
    open: "Solve the following science problem. Explain your reasoning and put the final answer in \\boxed{}, with its unit if it has one.\n\n"
    mc: "Answer the following multiple-choice question. Explain your reasoning and put only the letter of the correct option in \\boxed{}.\n\n"
  figure_patterns: ["<img", "the figure below", ...]
  mc:
    min_options: 4
    max_options: 10
    chance_correction: true
    to_open: false
    output_regex: '\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?\(?\s*([A-Ja-j])\b'
    option_format: "{letter}. {text}"
```

A source overrides any of these in its own `science:` (`science: {mc: {to_open: true}}`), and can set `kinds:`,
`options:` (the options' column), `unit:` (a column with the reference's unit, appended to it: SciBench's `4.5` and
`$10^{-19} \mathrm{J}$` become `4.5 \times 10^{-19} \mathrm{J}`) and its own `prompt.instruction` (a string, or
`{open: ..., mc: ...}`). The reward settings go into every row's `extra_info.verifier_kwargs`, so training scores
exactly as the measurement did; the prompt's `data.max_prompt_length` must be at least `prompt.max_prompt_tokens`
(1536 for 10-option questions).

## Sources

| source | license | what | used as |
|---|---|---|---|
| TIGER-Lab/WebInstruct-verified | apache-2.0 | 229k web questions with short answers, labelled answer_type, category, difficulty (54.6k physics, 24.0k chemistry, 5.7k biology) | open answers by kind; its own multiple choice |
| JustinTX/WildSci | CC BY 4.0 | 56.8k 10-option questions generated from Nature Communications papers, answers voted by several models (`voting_type`: all_aligned 13.6k, majority_aligned 11.7k, majority_divergent 16.2k, all_divergent 15.3k) | multiple choice, 10 options (all_aligned and majority_aligned; the vote disagreed with the answer in the others) |
| nvidia/OpenScience | CC BY 4.0 | synthetic multiple choice with DeepSeek-R1 majority-vote answers; 4-option files are science (OS-Q2.5-32B-4: 1 GB, OS-Q3-235B-4: 2.7 GB); the 10-option files mix in humanities and have no subject column | multiple choice, 4 options; numeric ones turned open |

Left out for non-commercial licenses (everything OpenEuroLLM publishes is public): MegaScience and
TextbookReasoning (CC BY-NC-SA 4.0), SCP-116K (CC BY-NC-SA 4.0, and no short answers), facebook/principia-collection
(CC BY-NC-SA 4.0). Not yet: GPQA-style questions with the right and wrong answers in separate columns (the options
would need shuffling), free-form answers (they need an LLM judge).

**Decontamination** (`decontaminate.evalsets` in the science configs): GPQA (gated: accept its terms on Hugging
Face, or the report lists it as not checked), MMLU-Pro, MMLU, SuperGPQA, SciBench, OlympiadBench physics,
WebInstruct's own test split. Add the Leonardo evaluation suite's sets when they are known. **Test sets** for the
comparison runs (`science_v1`): SciBench (numbers with units) and MMLU-Pro's physics, chemistry and biology
questions (10 options).

## The smoke set, and what it decides

`curate/configs/smoke_science.yaml`: 300 problems, frozen after its first pool.

| arm | source | problems |
|---|---|---|
| numbers with units: physics, chemistry, biology/engineering | WebInstruct | 85, 55, 15 |
| expressions (physics, chemistry) | WebInstruct | 45 |
| multiple choice, 4-5 options in the text | WebInstruct | 20 |
| multiple choice, 10 options: the model vote unanimous, or a majority | WildSci | 25, 25 |
| multiple choice, 4 options, numeric ones turned open | OpenScience | 30 |

The report's science sections answer:

1. **Which answer kinds give signal** ("Science: pass rates by answer kind"): pass rate, share mixed and expected
   mixed groups per kind. Weight science_v1 towards the kinds that give the most per problem.
   `spread` (also in summary.json) says how much the problems' true pass rates differ: the variance of the measured
   rates minus binomial noise, over p(1-p). Near 0, every problem has about the same pass rate, so mixed groups are
   luck and the selection can't tell problems apart.
2. **Does multiple-choice signal survive the chance correction** ("Multiple choice: chance correction"): raw and
   corrected expected mixed groups, problems at chance, eligible problems with and without the correction, position
   bias, and questions where most answers agree on another letter (a misconception, or a wrong model-written
   reference: read a few). If the corrected signal of a source is low, leave it out of science_v1; if 4 options
   fare much worse than 10, keep only 10-option sources (or turn more into open questions).
3. **Which tolerance** ("Science: tolerance"): pass rates and mixed problems at 0.5% to 10% relative error. A pass
   rate that keeps rising past 2% points at answers computed with other constants or rounded early (consider 3-5%);
   a jump only at 10% is wrong answers. The near-miss examples under the reward audit show what the reward refuses.
4. **Units** ("Science: units"): answers without a unit, with converted units, with a unit of another kind. Many
   answers without units: consider `units: strict` with an instruction that insists on units, or leave it.

Results: [results/smoke_science_v1.md](results/smoke_science_v1.md) (Prelude 9B, Dec 2026), and the decisions
for science_v1 that came from it; the full campaign: [results/science_v1.md](results/science_v1.md).
