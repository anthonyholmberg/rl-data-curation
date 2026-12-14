"""Made-up science datasets in the formats of the real ones, for tests/test_science_pipeline.py:

- webinstruct.jsonl  TIGER-Lab/WebInstruct-verified: id, question, answer (free text: "8.4 x 10-2 M", "48 degrees
                     Celcius"), answer_type (Float, Integer, Expression, String, Multiple Choice, ...), category
                     (Physics, Chemistry, Biology, Mathematics, ...), difficulty. Plus answers the pipeline must drop
                     (formulas, equations, words, two values, an image) and a question that needs a figure.
- wildsci.parquet    JustinTX/WildSci: question, options as a struct {A: ..., J: ...} (unused ones empty), answer
                     letter, voting_type, discipline. Plus a 3-option question, one whose answer isn't an option and
                     a select-all-that-apply one.
- openscience.jsonl  nvidia/OpenScience: input (question with "A: ..." option lines), output (a <think> trace ending
                     "The answer is ($\\boxed{C}$)."). Some questions have numeric options (to_open converts those
                     that don't point at their options).
- evals.jsonl        an evaluation set: one WebInstruct question copied, one unrelated.
"""
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq

WORDS = ("amber basin cedar delta ember falcon garnet harbor iris juniper kestrel lagoon meadow nectar orchid pepper "
         "quartz raven saffron thistle umber violet willow yarrow zephyr anvil bramble cobalt dune estuary fjord glacier "
         "hazel inlet jasper kelp lantern marble nutmeg obsidian pebble quill reef sable tundra urchin vessel walnut "
         "acorn beacon canyon dormouse egret fennel granite heron ivy jackal kiln lichen mango nettle otter "
         "plume quarry rook sorrel tern upland vole wren yucca zinnia alder bison cinder dahlia elk flint gecko").split()


def flavour(rng, n=12):
    return " ".join(rng.sample(WORDS, n))


# (question start, answer, answer_type, category): numbers with the units and notations seen in the real data
PHYSICS = [("A cart rolls down a ramp; find its final speed", "3.2 m/s", "Float"),
           ("Find the force on the block", "3.2N", "Float"), ("Find the charge on the sphere", "5.62 μC", "Float"),
           ("Find the charge stored on the plate", "1.50 µC", "Float"), ("Find the electric field strength", "3.36e14 N/C", "Float"),
           ("Find the work done by the winch", "9824.00 ft-lb", "Float"), ("Find the car's average speed", "54 miles/hr", "Float"),
           ("Find the final temperature of the water", "29.7^°C", "Float"), ("Find the energy released", "1.4e13 Joules", "Float"),
           ("Find the inductance of the coil", "1.98e-2 H", "Float"), ("Find the speed of the ion", "20,086 km/s", "Integer"),
           ("Find the heat absorbed", "1219 cal", "Integer"), ("Find the work done on the gas", "0.099Joule", "Float"),
           ("Find the orbital period", "0.707 yr", "Float"), ("Find the mass of the load", "9.08kg", "Float"),
           ("Find the speed of the river's current", "4.5 km/hr", "Float"), ("Find the displacement of the piston", "18.425 mm", "Float"),
           ("Find the magnetic field at the center", "2.408e-7 T", "Float"), ("Find the speed of the probe", "566/18 m/s", "Fraction"),
           ("Find the capacitance needed", "1/(42*pi)*10^(-2) F", "Expression"), ("Find the angle of the incline", "30°", "Integer"),
           ("Find the pressure in the tank", "150 kPa", "Integer"), ("Find the photon energy", "2.42", "Float"),
           ("Find the velocity vector of the boat", "-7i -j", "Expression"), ("Find the voltage across the resistor", "28.9 V", "Float"),
           ("Find the net force on the block at rest", "0 N", "Float"),                       # a reference of 0
           ("Find the radius {eq}R\n\n{/eq} of the orbit", "{eq}2.5 \\times 10^{3}\n\n{/eq} m", "Float"),   # study.com markup
           ("Find the flow through the orifice at 5 \times 10^3 Pa", "9.35\text{ L/s}", "Float")]   # \t became a tab
CHEMISTRY = [("Find the molarity of the acid", "8.4 x 10-2 M", "Float"), ("Find the number of molecules", "2.98e+20 molecules", "Float"),
             ("Find the entropy change", "+191.9 J/K", "Float"), ("Find the rate constant", "1.82e-2 (M.s)^-1", "Float"),
             ("Find the boiling point reached", "48 degrees Celcius", "Integer"), ("Find the molar mass", "40.08 g/mol", "Float"),
             ("Find the pH of the solution", "7.1", "Float"), ("Find the number of atoms", "2.679 x 10²³", "Float"),
             ("Find the volume of gas", "1680 mL", "Integer"), ("Find the count of water molecules", "1.70 * 10^26 water molecules", "Float")]
DROPPED = [("Write the formula of calcium fluoride", "CaF2", "String"), ("Name the alkene", "C5H10", "String"),
           ("Balance the equation", "2 CH_3COOH + CaC_3H_7O_6P -> Ca(CH_3COO)_2 + C_3H_9O_6P", "Expression"),
           ("Name the crystal structure", "face-centered cubic", "String"),
           ("Find the masses of both salts", "2.13 g of NaHCO3 and 7.92 g of Na2CO3", "Float"),
           ("Draw the Lewis structure", "<img src=\"/cimages/azanide.png\" />", "Other"), ("Is the reaction spontaneous", "Yes", "Boolean")]


WI_MC = [  # (question, reference): labels alone on their lines, out of order
    ("What is the scientific name for modern humans (FLAVOUR)?\n \n\na.\nAustralopithecus\nc.\nHomo habilis\nb.\n"
     "Homo erectus\nd.\nHomo sapiens", "d"),
    # options in {eq} markup, across blank lines
    ("Steam is passed into {eq}22 \\ gm\n\n{/eq} of water (FLAVOUR). The mass of water present is:\n\na. {eq}24.83 \\ gm\n\n"
     "{/eq}\n\nb.  {eq}24 \\ gm\n\n{/eq}\n\nc. {eq}36.6 \\ gm\n\n{/eq}\n\nd. {eq}30 \\ gm\n\n{/eq}", "A"),
    # inline A) ... B) ...
    ("What is the minimum thickness of the gasoline film (FLAVOUR)?\n\nA) 500nm   B)400nm C)100nm   D)200nm  E)300nm", "C"),
    # a final bullet list, letters implied
    ("Which correctly describes an electrode in a voltaic cell (FLAVOUR)?\n \n\n-Copper atoms become ions at the anode.\n"
     "-Hydrogen ions become hydrogen at the cathode.\n-Copper ions become atoms at the cathode. \n-Hydrogen becomes ions at "
     "the anode.", "C"),
    ("Which series shows a correct path of energy flow in a marine food chain (FLAVOUR)?", "A"),   # options missing
    ("Identify common properties of liquid crystal molecules (FLAVOUR):\n\na. ions\n\nb. aromatic groups\n\nc. polar "
     "groups\n\nd. long molecules", "b, c, d"),                                                     # several letters
    ("Is the collision elastic (FLAVOUR)?\na. yes\nb. no\nc. cannot tell", "a"),                    # 3 options
]


def webinstruct_rows(rng):
    rows, i = [], 0
    diffs = ["Junior High School", "Senior High School", "University", "PhD"]
    for cat, items in (("Physics", PHYSICS), ("Chemistry", CHEMISTRY), ("Chemistry", DROPPED)):
        for q, a, t in items:
            i += 1
            rows.append({"id": str(100000 + i), "question": f"{q} ({flavour(rng)}). Give a numerical answer.",
                         "answer": a, "answer_type": t, "category": cat, "difficulty": diffs[i % 4]})
    for k in range(3):   # multiple choice inside WebInstruct (the open-answer source filters it out)
        rows.append({"id": f"mc{k}", "question": f"Which is a vector ({flavour(rng)})?\na. mass\nb. speed\nc. velocity\nd. time",
                     "answer": "c", "answer_type": "Multiple Choice", "category": "Physics", "difficulty": "University"})
    for k, (q, a) in enumerate(WI_MC):   # the formats found in the real data (smoke_science pool, Dec 2026)
        rows.append({"id": f"mcx{k}", "question": q.replace("FLAVOUR", flavour(rng)), "answer": a,
                     "answer_type": "Multiple Choice", "category": "Physics", "difficulty": "University"})
    rows.append({"id": "bio1", "question": f"How many chromosomes ({flavour(rng)})?", "answer": "46", "answer_type": "Integer",
                 "category": "Biology", "difficulty": "Senior High School"})
    rows.append({"id": "math1", "question": f"Solve for x ({flavour(rng)}).", "answer": "5", "answer_type": "Integer",
                 "category": "Mathematics", "difficulty": "Senior High School"})
    rows.append({"id": "fig1", "question": f"Find the tension in the rope shown in the figure ({flavour(rng)}).",
                 "answer": "12 N", "answer_type": "Float", "category": "Physics", "difficulty": "University"})
    return rows


MC_TOPICS = ["hot-electron injection through a Schottky barrier", "polarisability in a machine-learned fingerprint",
             "switching one of two metalenses off", "resonance of hyperpolarized spins in diamond",
             "strain in a perovskite thin film", "charge transport in an organic semiconductor",
             "nitrogen fixation by a soil bacterium", "spin waves in a ferromagnetic stripe",
             "catalysis on a single-atom platinum site", "folding kinetics of a small protein",
             "ion channels in a lipid membrane", "phonons in a layered crystal", "a gene circuit in yeast",
             "lithium plating in a battery anode", "ozone chemistry in the stratosphere"]


def wildsci_rows(rng):
    rows = []
    for i, topic in enumerate(MC_TOPICS):
        opts = {L: f"mechanism {L.lower()} of {rng.choice(WORDS)} {rng.choice(WORDS)}" for L in "ABCDEFGHIJ"}
        rows.append({"paper_id": f"s4146{i}", "discipline": rng.choice(["Physics", "Chemistry", "Biology"]),
                     "question": f"In a study of {topic} ({flavour(rng)}), what explains the observed effect?",
                     "options": opts, "answer": "ABCDEFGHIJ"[i % 10], "voting_type": "majority_aligned"})
    rows[0]["voting_type"] = "majority_divergent"            # left out by the where filter
    for r in rows[10:]:
        r["voting_type"] = "all_aligned"
    rows[1]["options"] = {L: (f"opt {L}" if L in "ABC" else "") for L in "ABCDEFGHIJ"}   # 3 options: too few
    rows[1]["answer"] = "B"
    rows[2]["answer"] = "K"                                    # not an option
    rows[3]["question"] = f"Select all that apply about {MC_TOPICS[3]} ({flavour(rng)})."
    return rows


def openscience_rows(rng):
    rows = []
    for i in range(10):   # options in words
        q = f"Which process ({flavour(rng)}) dominates in case {i}?"
        opts = [f"{rng.choice(WORDS)} {rng.choice(WORDS)} process" for _ in range(4)]
        if i == 0:   # an option whose text runs onto a second line
            opts[0] += "\nwhich continues on the next line"
        rows.append((q, opts, "ABCD"[i % 4]))
    for i in range(5):    # numeric options: open questions with to_open
        v = 2.0 + i
        q = f"A spring ({flavour(rng)}) is stretched by {v} cm; find the stored energy."
        opts = [f"{v * 0.1:.2f} J", f"{v * 0.2:.2f} J", f"{v * 0.3:.2f} J", f"{v * 0.4:.2f} J"]
        rows.append((q, opts, "ABCD"[i % 4]))
    q = f"Which of the following ({flavour(rng)}) is the stored energy?"   # points at its options: stays MC
    rows.append((q, ["0.10 J", "0.20 J", "0.30 J", "0.40 J"], "B"))
    out = []
    for q, opts, letter in rows:
        text = q + "\n" + "\n".join(f"{L}: {o}" for L, o in zip("ABCD", opts))
        out.append({"input": text, "output": f"<think>\nCompare the options.\n</think>\n\nThe answer is ($\\boxed{{{letter}}}$)."})
    return out


def write(tmp):
    rng = random.Random(11)
    wi, ws, os_ = webinstruct_rows(rng), wildsci_rows(rng), openscience_rows(rng)
    with open(tmp / "webinstruct.jsonl", "w") as f:
        for r in wi:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pq.write_table(pa.Table.from_pylist(ws), tmp / "wildsci.parquet")
    with open(tmp / "openscience.jsonl", "w") as f:
        for r in os_:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    copied = wi[5]["question"]
    with open(tmp / "evals.jsonl", "w") as f:
        for q in (copied, f"What limits the efficiency of a heat engine ({flavour(rng)})?"):
            f.write(json.dumps({"question": q}) + "\n")
    return {"contaminated": copied, "webinstruct": wi, "wildsci": ws, "openscience": os_}
