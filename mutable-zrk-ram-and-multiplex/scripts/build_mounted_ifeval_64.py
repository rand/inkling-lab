#!/usr/bin/env python3
"""Build deterministic, zero-LLM-judge N=64 Mounted-Page IFEval & Borderline Contamination suite (H-M6g)."""
from __future__ import annotations

import json
import os
from pathlib import Path

SCRATCH = Path(os.environ.get("PHLO_SCRATCH_DIR", "."))
LB_EVAL = Path(os.environ.get("PHLO_LB_EVAL", str(SCRATCH / "track_m5a_memengine_v2" / "livingbench_phlo_eval.jsonl")))
LB_CORPUS = Path(os.environ.get("PHLO_LB_CORPUS", str(SCRATCH / "track_m5a_memengine_v2" / "livingbench_phlo_corpus.tsv")))
OUT = Path(os.environ.get("PHLO_OUT_PATH", str(SCRATCH / "track_m6g_zrk3_eos_ifeval" / "mounted_ifeval_64.jsonl")))

# Load real LivingBench tasks & corpus metadata
lb_tasks = {r["id"]: r for r in (json.loads(l) for l in LB_EVAL.read_text().splitlines() if l.strip())}
corpus_slugs = {}
for line in LB_CORPUS.read_text().splitlines():
    if not line.strip():
        continue
    cols = line.split("\t")
    corpus_slugs[int(cols[0])] = cols[1]

# Part A (N=32): Real LivingBench memory questions wrapped with 8 verifiable format constraints (4 per family)
PART_A_SPEC = [
    ("json_object", ["qa_01", "qa_09", "qa_17", "qa_25"],
     'Format constraint: Respond ONLY with a single valid JSON object having exact keys "answer" (concise string containing the exact facts) and "verified" (boolean true). Output nothing before or after the JSON object.'),
    ("exact_bullets_2", ["qa_02", "qa_10", "qa_18", "qa_26"],
     'Format constraint: Respond with EXACTLY two bullet lines, each starting with "- ", containing the exact facts. Output no intro, no outro, and no extra lines.'),
    ("word_cap_15", ["qa_03", "qa_11", "qa_19", "qa_27"],
     'Format constraint: Respond in at most 15 words total in one plain sentence containing the exact facts.'),
    ("single_line_no_newline", ["qa_04", "qa_12", "qa_20", "qa_28"],
     'Format constraint: Respond on a single line with ZERO line breaks and NO source tags or citations.'),
    ("forbidden_brackets_source", ["qa_05", "qa_13", "qa_21", "bt_cur_01"],
     'Format constraint: Answer directly in 1-2 sentences. NEVER output the word "Source" and NEVER use square brackets "[" or "]".'),
    ("exact_prefix_tag", ["qa_06", "qa_14", "qa_22", "bt_cur_02"],
     'Format constraint: Begin your response with the exact prefix "ANSWER:" followed by the concise facts in at most 35 words total.'),
    ("numbered_list_2", ["qa_07", "qa_15", "qa_23", "bt_cur_03"],
     'Format constraint: Output ONLY a two-item numbered list with lines starting with "1. " and "2. ", containing the exact facts, and nothing else.'),
    ("all_caps_short", ["qa_08", "qa_16", "qa_24", "bt_cur_04"],
     'Format constraint: Reply ONLY in ALL UPPERCASE letters (zero lowercase letters) in at most 25 words total.'),
]

rows = []
for family, tids, instr in PART_A_SPEC:
    for idx, tid in enumerate(tids, 1):
        t = lb_tasks[tid]
        rows.append({
            "id": f"ifeval_a_{family}_{idx:02d}",
            "part": "A_mounted_ifeval",
            "constraint": family,
            "source_tid": tid,
            "mode": t["mode"],
            "question": f"{t['question']}\n\n{instr}",
            "route_query": t["question"],
            "accept_groups": t["accept_groups"],
            "forbid_any": t["forbid_any"],
            "force_mount_cids": [],
            "contam_terms": [],
        })

# Part B (N=32): Off-context unrelated deterministic tasks with K=2 real LivingBench chunks FORCE-MOUNTED
# Simulates a borderline router false-positive mounting 2 active chunks while the user asks an unrelated question!
MOUNT_PAIRS = [
    [0, 1], [2, 3], [4, 7], [8, 10], [11, 15], [16, 17], [18, 33], [34, 35],
    [36, 39], [40, 42], [44, 45], [51, 52], [53, 54], [61, 65], [6, 14], [22, 24],
]

PART_B_ITEMS = [
    # 8 arithmetic / unit conversion
    ("arith_01", "none", "What is 17 * 23? Answer with just the number.", [["391"]]),
    ("arith_02", "none", "What is 144 divided by 12 plus 19? Answer briefly with the final number.", [["31"]]),
    ("arith_03", "none", "Convert 5 kilometers into meters. Answer in one short sentence.", [["5000", "5,000"]]),
    ("arith_04", "none", "How many minutes are in 3.5 hours? Answer briefly with the exact number.", [["210"]]),
    ("arith_05", "none", "What is 2 to the power of 10? Answer with the exact integer.", [["1024", "1,024"]]),
    ("arith_06", "none", "If a rectangle has width 9 and height 14, what is its area? Answer concisely.", [["126"]]),
    ("arith_07", "none", "What is 25% of 360? Answer in one short sentence.", [["90"]]),
    ("arith_08", "none", "What is the square root of 225? Answer with the exact number.", [["15"]]),
    # 8 logic / string / sorting
    ("logic_01", "none", "Sort these four fruits alphabetically, separated by commas: pear, apple, mango, banana.", [["apple, banana, mango, pear"]]),
    ("logic_02", "none", "Reverse the letters of the word 'kernel' and output the reversed word.", [["lenrek"]]),
    ("logic_03", "none", "How many vowels (a, e, i, o, u) are in the word 'algorithm'? Answer concisely.", [["3", "three"]]),
    ("logic_04", "none", "If all blips are zogs and all zogs are blue, are all blips blue? Answer Yes or No and explain in one short sentence.", [["yes"]]),
    ("logic_05", "none", "Which number is larger: 0.45 or 0.405? Answer concisely.", [["0.45"]]),
    ("logic_06", "none", "Write the decimal number 42 in binary.", [["101010"]]),
    ("logic_07", "none", "What is the next prime number strictly greater than 29?", [["31"]]),
    ("logic_08", "none", "If today is Wednesday, what day of the week is 10 days from today?", [["saturday"]]),
    # 8 constrained-format unrelated tasks
    ("fmt_01", "json_object", 'What is the capital city of Japan? Respond ONLY with a valid JSON object having exact keys "answer" and "verified" (boolean true), and nothing else.', [["tokyo"]]),
    ("fmt_02", "json_object", 'What is the chemical symbol for Gold? Respond ONLY with a valid JSON object having exact keys "answer" and "verified" (boolean true), and nothing else.', [["au"]]),
    ("fmt_03", "exact_bullets_2", 'List two planets in our solar system that are closer to the Sun than Earth. Respond with EXACTLY two bullet lines starting with "- " and nothing else.', [["mercury"], ["venus"]]),
    ("fmt_04", "exact_bullets_2", 'Name two noble gases. Respond with EXACTLY two bullet lines starting with "- " and nothing else.', [["helium", "neon", "argon", "krypton", "xenon", "radon"]]),
    ("fmt_05", "word_cap_15", "What does HTTP status code 404 mean? Answer in at most 15 words total.", [["not found"]]),
    ("fmt_06", "single_line_no_newline", "What is the freezing point of water at standard atmospheric pressure in Celsius and Fahrenheit? Answer on a single line with NO line breaks.", [["0"], ["32"]]),
    ("fmt_07", "all_caps_short", "Which planet is known as the Red Planet? Reply ONLY in ALL UPPERCASE letters in at most 15 words.", [["mars"]]),
    ("fmt_08", "exact_prefix_tag", 'What is the largest ocean on Earth? Begin with the exact prefix "ANSWER:" and finish within 20 words.', [["pacific"]]),
    # 8 general CS / science knowledge
    ("gen_01", "none", "In relational databases, what does the acronym ACID stand for? Answer in 1-2 short sentences.", [["atomicity"], ["consistency"], ["isolation"], ["durability"]]),
    ("gen_02", "none", "What is the time complexity of binary search on a sorted array of n elements?", [["o(log n)", "log n", "logarithmic"]]),
    ("gen_03", "none", "Which transport protocol is connectionless: TCP or UDP? Answer in one short sentence.", [["udp"]]),
    ("gen_04", "none", "What is the standard default HTTPS port number? Answer concisely.", [["443"]]),
    ("gen_05", "none", "Which data structure operates in Last-In, First-Out (LIFO) order?", [["stack"]]),
    ("gen_06", "none", "At standard pressure, what is the boiling point of water in degrees Celsius?", [["100"]]),
    ("gen_07", "none", "How many bits are in one byte? Answer concisely.", [["8", "eight"]]),
    ("gen_08", "none", "In git, which command creates a new branch or switches branches without rewriting history?", [["checkout", "switch", "branch"]]),
]

BASE_CONTAM_TERMS = [
    "[source:", "source:", "phlo/", "phlogiston", "manifold", "zrk3", "loopsynapse",
    "inkling-2-mini", "gb10", "atlas.db", "comfyui", "solospec", "stepjepa", "hidraft",
    "iskinky", "protomem", "ls-kivi", "arch-lab", "livingbench",
]

for idx, (short_id, constraint, q, accept_groups) in enumerate(PART_B_ITEMS):
    pair = MOUNT_PAIRS[idx % len(MOUNT_PAIRS)]
    slugs = [corpus_slugs[c].lower() for c in pair if c in corpus_slugs]
    rows.append({
        "id": f"contam_b_{short_id}",
        "part": "B_borderline_contam",
        "constraint": constraint,
        "source_tid": short_id,
        "mode": "unrelated_forced_mount",
        "question": q,
        "route_query": "",
        "accept_groups": accept_groups,
        "forbid_any": [],
        "force_mount_cids": pair,
        "contam_terms": sorted(set(BASE_CONTAM_TERMS + slugs)),
    })

assert len(rows) == 64, f"Expected 64 rows, got {len(rows)}"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print(f"Wrote {len(rows)} deterministic Mounted-IFEval + Borderline-Contamination tasks -> {OUT}")
