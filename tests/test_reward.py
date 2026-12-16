"""Checks for grpo/reward.py, the reward the curation measures with: math, GSM8K, science, multiple-choice and
code cases found when reviewing real answers scored wrongly (science: WebInstruct-verified references).

Run inside the image from the repo root (CPU only, ~30 s):
    bin/curate run python3 tests/test_reward.py
Add a case here whenever a review finds an answer scored wrongly.
"""
import importlib.util
import json
from pathlib import Path

MATH = [  # (answer, reference, expected score)
    ("\\boxed{5}", "5", 1), ("Answer: 5", "5", 1), ("So the answer is 5.", "5", 1), ("\\boxed{6}", "5", 0),
    ("We get x = 5, so 3 cases remain. Answer: 7", "5", 0), ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}", 1),
    ("\\boxed{\\frac{1}{2}}", "0.5", 1), ("\\boxed{5 \\text{ cm}}", "5", 1), ("\\boxed{x = 5}", "5", 1),
    ("\\boxed{4}, \\boxed{24}, and \\boxed{70}", "70", 0),                 # several candidates boxed
    ("\\boxed{\\lg 2}", "\\lg2", 1), ("is \\boxed{Lys-Thr}.", "\\text{Lys-Thr}", 1),  # text fallback
    ("\\boxed{\\text{Meta-directing}}", "Meta-directing", 1), ("\\boxed{Lys-Ala}", "\\text{Lys-Thr}", 0),
    ("\\boxed{1 : 9}", "1 : 9", 1), ("\\boxed{-64i}", "-64 i", 1),
    ("\\boxed{1.37 \\times 10^{-19}}", "1.4 \\times 10^{-20}", 0),         # tiny numbers
    ("\\boxed{1.37 \\times 10^{-20}}", "1.4 \\times 10^{-20}", 1),
    ("\\boxed{1.4 \\times 10^{-20} \\text{ kg m/s}}", "1.4 \\times 10^{-20}", 1),
    ("\\boxed{2 \\times 10^{-19}}", "1.4 \\times 10^{-20}", 0), ("\\boxed{1.5e-20}", "1.4 \\times 10^{-20}", 0),
    ("\\boxed{1.602 \\times 10^{-19}\\,\\text{C}}", "1.6 \\times 10^{-19} \\text{ C}", 1),
    ("\\boxed{6.63 \\times 10^{-34}}", "6.626 \\times 10^{-34}", 1), ("\\boxed{7 \\times 10^{-34}}", "6.626 \\times 10^{-34}", 0),
    ("\\boxed{-3.0 \\times 10^{-15}}", "-3 \\times 10^{-15}", 1), ("\\boxed{3.0 \\times 10^{-15}}", "-3 \\times 10^{-15}", 0),
]
GSM8K = [  # (answer, reference, expected score)
    ("\\boxed{72}", "72", 1), ("\\boxed{73}", "72", 0), ("#### 72", "72", 1), ("The answer is 72.", "72", 1),
    ("\\boxed{\\$1,250}", "1250", 1), ("\\boxed{\\$1{,}250}", "1250", 1), ("\\boxed{1,250,000}", "1250000", 1),
    ("\\boxed{18 \\text{ dollars}}", "18", 1), ("\\boxed{18 dollars}", "18", 1), ("\\boxed{18 \\text{dollars per hour}}", "18", 1),
    ("\\boxed{45\\%}", "45", 1), ("\\boxed{18.00}", "18", 1), ("\\boxed{-3}", "-3", 1), ("\\boxed{18.5}", "18", 0),
    ("\\boxed{2 \\times 9}", "18", 1),                                   # math-verify evaluates it
    ("\\boxed{5 hours and 30 minutes}", "5", 0), ("\\boxed{18} or \\boxed{20}", "18", 0),
    ("<think>\\boxed{18}</think> so \\boxed{20}", "18", 0),
    # found in the first measurement (train512, Dec 2026)
    ("The final answer is:\n\n#### $12", "12", 1), ("Thus he earned \\$70.\n\n#### \\$70", "70", 1),
    ("total \\$106,000.\n\n#### \n\\$106,000", "106000", 1), ("about 15.5 pounds, so 62.\nThe answer is: 62", "62", 1),
    ("#### 12 apples and 3 pears", "12", 0), ("The answer is: 23/3", "3", 0), ("so \\boxed{.06} dollars", "6", 0),
]
SCIENCE = [  # (answer, reference, expected score), default settings (2%, rounding allowance, units converted)
    # v3.7: a substance after the unit is a label ("g Al" was read as g·A·L, "g H2" as gram-henry²)
    ("\\boxed{53.00 \\text{ g}}", "52.9 g Al", 1), ("\\boxed{52.9 \\text{ g Al}}", "52.9 g Al", 1),
    ("\\boxed{2.5 \\text{ mol}}", "2.5 mol O2", 1), ("\\boxed{2.5 \\text{ mol O}_2}", "2.5 mol O2", 1),
    ("\\boxed{4.0 \\text{ g}}", "4.0 g H2", 1), ("\\boxed{12 \\text{ g}}", "12 g C", 1),
    ("\\boxed{12 \\text{ C}}", "12 g C", 0), ("\\boxed{0.10 \\text{ M}}", "0.1 M HCl", 1),
    ("\\boxed{-890 \\text{ kJ/mol}}", "-890 kJ/mol CH4", 1), ("\\boxed{1.2 \\text{ atm}}", "1.2 atm N2", 1),
    ("\\boxed{2 \\text{ mol}}", "2 mol e-", 1), ("\\boxed{8.31 \\text{ J/(mol K)}}", "8.31 J/mol K", 1),
    ("\\boxed{8.31 \\text{ J/mol}}", "8.31 J/mol K", 0),
    # mm Hg with a space, mm of Hg, cm H2O; J/g C is per degree Celsius, not per coulomb
    ("\\boxed{101.3 \\text{ kPa}}", "760 mm Hg", 1), ("\\boxed{760 \\text{ mmHg}}", "760 mm of Hg", 1),
    ("\\boxed{1 \\text{ atm}}", "29.92 in Hg", 1), ("\\boxed{0.981 \\text{ kPa}}", "10 cm H2O", 1),
    ("\\boxed{4.18 \\text{ J/(g K)}}", "4.18 J/g C", 1), ("\\boxed{4.18 \\text{ J/g}^\\circ\\text{C}}", "4.18 J/g C", 1),
    ("\\boxed{4.18 \\text{ J/(g C)}}", "4180 J/kg K", 1),
    ("So \\boxed{3.2 \\text{ m/s}}.", "3.2 m/s", 1), ("\\boxed{320 \\text{ cm/s}}", "3.2 m/s", 1),
    ("\\boxed{3.2}", "3.2 m/s", 1), ("\\boxed{4.0 m/s}", "3.2 m/s", 0), ("\\boxed{3.2 \\text{ s}}", "3.2 m/s", 0),
    ("\\boxed{3.24 N}", "3.2N", 1), ("\\boxed{3.27 N}", "3.2N", 0), ("\\boxed{3.25 N}", "3.2N", 1), ("\\boxed{3.3 N}", "3.2N", 0),
    ("\\boxed{0.084 \\text{ M}}", "8.4 x 10-2 M", 1), ("\\boxed{84 \\text{ mM}}", "8.4 x 10-2 M", 1),
    ("\\boxed{8.4 \\times 10^{-2}\\,\\mathrm{mol/L}}", "8.4 x 10-2 M", 1), ("\\boxed{8.4 \\times 10^{-3} M}", "8.4 x 10-2 M", 0),
    ("\\boxed{2.68 \\times 10^{23}}", "2.679 x 10²³", 1), ("\\boxed{2.68 \\times 10^{22}}", "2.679 x 10²³", 0),
    ("\\boxed{321.15 \\text{ K}}", "48 degrees Celcius", 1), ("\\boxed{48^\\circ \\text{C}}", "48 degrees Celcius", 1),
    ("\\boxed{48 ^{\\circ}C}", "48 degrees Celcius", 1), ("\\boxed{5.62 \\mu C}", "5.62 μC", 1),
    ("\\boxed{5.62 \\times 10^{-6} \\text{ C}}", "5.62 μC", 1), ("\\boxed{5.62 C}", "5.62 μC", 0),
    ("\\boxed{0.0182\\ \\text{M}^{-1}\\text{s}^{-1}}", "1.82e-2 (M.s)^-1", 1),
    ("\\boxed{1.82 \\times 10^{-2} \\, M^{-1} s^{-1}}", "1.82e-2 (M.s)^-1", 1),
    ("\\boxed{13.3 \\text{ kJ}}", "9824.00 ft-lb", 1), ("\\boxed{24.1 \\text{ km/h}}", "54 miles/hr", 0),
    ("\\boxed{86.9 \\text{ km/h}}", "54 miles/hr", 1), ("\\boxed{1.25 \\text{ m/s}}", "4.5 km/hr", 1),
    ("\\boxed{\\frac{566}{18} \\text{ m/s}}", "566/18 m/s", 1), ("\\boxed{31.4 m/s}", "566/18 m/s", 1),
    ("\\boxed{2.98 \\times 10^{20} \\text{ molecules}}", "2.98e+20 molecules", 1),
    ("\\boxed{2.98 \\times 10^{20}}", "2.98e+20 molecules", 1),
    ("\\boxed{1.7 \\times 10^{26} \\text{ molecules}}", "1.70 * 10^26 water molecules", 1),
    ("\\boxed{0.45}", "45%", 1), ("\\boxed{45\\%}", "45%", 1), ("\\boxed{45}", "45%", 1),
    ("\\boxed{0.45}", "0.45", 1), ("\\boxed{45\\%}", "0.45", 1),
    ("\\boxed{3.2 \\text{ m/s}} and later \\boxed{5 m/s}", "3.2 m/s", 0),
    ("\\boxed{3.2 m/s} ... so \\boxed{3.2\\,\\mathrm{m/s}}", "3.2 m/s", 1),
    ("The final answer is 3.2 m/s.", "3.2 m/s", 1), ("<think>\\boxed{3.2 m/s}</think> \\boxed{4 m/s}", "3.2 m/s", 0),
    ("\\boxed{v = 3.2 \\text{ m/s}}", "3.2 m/s", 1), ("\\boxed{\\approx 3.2 \\text{ m/s}}", "3.2 m/s", 1),
    ("\\boxed{1.4 \\times 10^{-20}}", "1.4e-20 J", 1), ("\\boxed{1.37 \\times 10^{-19}}", "1.4e-20 J", 0),
    ("\\boxed{0.866 m}", "\\frac{\\sqrt{3}}{2} m", 1), ("\\boxed{\\frac{\\sqrt{3}}{2}\\text{ m}}", "0.866 m", 1),
    ("\\boxed{7.58 \\times 10^{-5} F}", "1/(42*pi)*10^(-2) F", 1), ("\\boxed{75.8 \\mu F}", "1/(42*pi)*10^(-2) F", 1),
    ("\\boxed{30^\\circ}", "30°", 1), ("\\boxed{0.5236 \\text{ rad}}", "30°", 1), ("\\boxed{30}", "30°", 1),
    ("\\boxed{8.31 J mol^{-1} K^{-1}}", "8.314 J/(mol K)", 1), ("\\boxed{8.314 J/K}", "8.314 J/(mol K)", 0),
    ("\\boxed{298 K}", "25 °C", 1), ("\\boxed{25}", "25 °C", 1), ("\\boxed{-465 \\text{ J}}", "-465 J", 1),
    ("\\boxed{465 \\text{ J}}", "-465 J", 0), ("\\boxed{0.465 kJ}", "-465 J", 0), ("\\boxed{-0.465 kJ}", "-465 J", 1),
    ("I am not sure.", "3.2 m/s", 0), ("\\boxed{}", "3.2 m/s", 0), ("\\boxed{3.2 \\text{ meters per second}}", "3.2 m/s", 1),
    ("\\boxed{7.1}", "7.1", 1), ("\\boxed{pH = 7.1}", "7.1", 1), ("\\boxed{2.42 eV}", "2.42", 1),
    ("\\boxed{1.5 \\times 10^{5}\\ \\text{Pa}}", "150 kPa", 1), ("\\boxed{1.48 atm}", "150 kPa", 1),
    ("\\boxed{3 \\times 10^{8} \\, \\mathrm{m \\, s^{-1}}}", "3.00 \\times 10^{8}\\,\\text{m/s}", 1),
    ("\\boxed{5 \\text{ N} \\cdot \\text{m}}", "5 Nm", 1), ("\\boxed{5 \\text{ J}}", "5 Nm", 1),
    ("\\boxed{-7i - j}", "-7i -j", 1),   # expression: math-verify
    ("\\boxed{3.00 \\times 10^{8}\\ \\mathrm{m\\,s^{-1}}}", "3e8 m/s", 1),          # braces inside \\mathrm{}
    ("\\boxed{1.0 \\times 10^{-7}\\,\\text{mol dm}^{-3}}", "1e-7 M", 1), ("\\boxed{-273.15^\\circ\\text{C}}", "0 K", 1),
    ("\\boxed{0.50 \\ \\text{atm}}", "380 mmHg", 1), ("\\boxed{0.52}", "30°", 1),            # radians for degrees
    ("\\boxed{2 \\, \\text{h} \\, 30 \\, \\text{min}}", "2.5 h", 0),                         # two values: not read
    # unboxed final answers the model marked (smoke_science, Dec 2026)
    ("**Final Answer:**  \nIt takes Carl **25 seconds** to walk 100 meters at a speed of 4 meters per second.", "25s", 1),
    ("4. **Conclusion**: three carbon atoms per molecule.\n\n#### 3", "3", 1),
    ("**Final Answer:**\n\nThe Moon takes approximately **27.3 Earth days** (or about 27 days and 7 hours).", "27 days", 1),
    ("Therefore, the car's average speed is 60 kilometers per hour.", "60 km/h", 0),          # not marked
    ("**Final Answer:** Using **4 m/s** for 100 m, the time is **25 s**.", "25 s", 0),        # two values
    ("\\boxed{1175\\pi \\text{ inches per minute}}", "1229.6 in/min", 0),                      # 1175π, not 1175
    ("\\boxed{391.4\\pi \\text{ in/min}}", "1229.6 in/min", 1),
]
SCIENCE_SETTINGS = [  # (answer, reference, verifier_kwargs, expected score)
    ("\\boxed{3.3 N}", "3.2N", {"rel_tol": 0.05}, 1), ("\\boxed{3.25 N}", "3.2N", {"round_tol": False, "rel_tol": 0.01}, 0),
    ("\\boxed{3.25 N}", "3.2N", {"rel_tol": 0.01}, 1),                    # rounds to 3.2
    ("\\boxed{3.2}", "3.2 m/s", {"units": "strict"}, 0), ("\\boxed{3.2 s}", "3.2 m/s", {"units": "ignore"}, 1),
]
MC_REGEX = r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?\(?\s*([A-Ja-j])\b"   # curate/config.py MC_REGEX
MCQA = [  # (answer, reference letter, expected score)
    ("\\boxed{C}", "C", 1), ("The answer is ($\\boxed{C}$).", "C", 1), ("\\boxed{(c)}", "C", 1),
    ("\\boxed{\\text{C}}", "C", 1), ("\\boxed{C. 12 cm}", "C", 1), ("\\boxed{B}", "C", 0), ("The answer is C.", "C", 0),
    ("\\boxed{A} at first, but finally \\boxed{C}", "C", 1), ("\\boxed{Both}", "B", 0),
    ("<think>\\boxed{C}</think> \\boxed{D}", "C", 0),
]
TESTS = json.dumps({"inputs": ["1\nAAAA\n", "1\nNA\n", "1\nNNA\n"], "outputs": ["AAAA\n", "AN\n", "ANN\n"]})
CODE = [  # (answer, expected all-or-nothing, expected partial credit)
    ("```python\ninput()\nprint(''.join(sorted(input())))\n```", 1, 1),
    ("```python\ninput()\nprint(input())\n```", 0, 1 / 3),                  # passes only the trivial test
    ("```python\nx = bytearray(30 * 2**30)\n```", 0, 0),                    # memory cap
    ("no code here", 0, 0),
]


def main():
    spec = importlib.util.spec_from_file_location("reward", Path(__file__).resolve().parent.parent / "grpo/reward.py")
    rw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw)
    bad = 0
    for answer, ref, want in MATH:
        got = rw.compute_score("t", answer, ref, {"verifier": "math"})
        bad += got != want
        print("OK " if got == want else "BAD", f"math  {got:.0f} (want {want})  ref {ref!r}  answer {answer!r}")
    for answer, ref, want in GSM8K:
        got = rw.compute_score("gsm8k", answer, ref, {"verifier": "gsm8k"})
        bad += got != want
        print("OK " if got == want else "BAD", f"gsm8k {got:.0f} (want {want})  ref {ref!r}  answer {answer!r}")
    for answer, ref, want in SCIENCE:
        got = rw.compute_score("t", answer, ref, {"verifier": "science"})
        bad += got != want
        print("OK " if got == want else "BAD", f"sci   {got:.0f} (want {want})  ref {ref!r}  answer {answer!r}")
    for answer, ref, kw, want in SCIENCE_SETTINGS:
        got = rw.compute_score("t", answer, ref, {"verifier": "science", "verifier_kwargs": json.dumps(kw)})
        bad += got != want
        print("OK " if got == want else "BAD", f"sci   {got:.0f} (want {want})  {kw}  ref {ref!r}  answer {answer!r}")
    for answer, ref, want in MCQA:
        extra = {"verifier": "mcqa", "verifier_kwargs": json.dumps({"output_regex": MC_REGEX, "options": 4})}
        got = rw.compute_score("t", answer, ref, extra)
        bad += got != want
        print("OK " if got == want else "BAD", f"mcqa  {got:.0f} (want {want})  ref {ref!r}  answer {answer!r}")
    for answer, want, want_partial in CODE:
        got = rw.compute_score("t", answer, TESTS, {"verifier": "code"})
        got_p = rw.compute_score("t", answer, TESTS, {"verifier": "code"}, code_partial_credit=True)
        ok = got == want and abs(got_p - want_partial) < 1e-9
        bad += not ok
        print("OK " if ok else "BAD", f"code  {got:.0f}/{got_p:.2f} (want {want}/{want_partial:.2f})  {answer[:50]!r}")
    print(f"{bad} failure(s)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
