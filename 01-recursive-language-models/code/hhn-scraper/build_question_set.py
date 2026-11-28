"""
build_question_set.py  —  Step 2 of 2

Builds JSON-2 (JSONL): one question set per program.
Each record has question, answer, and references pointing
to exact paths inside JSON-1 (_document.json).

Reference format:
  "<Program> → <Document_Type> → extracted_facts → <field>"

Output:
  data/benchmark/<Program>/<Program>_questions.jsonl
"""

import os
import json
import uuid
import random
import glob
from utils import create_folder, clean_filename

BENCHMARK_ROOT = "data/benchmark"

# ── Distractor pools ──────────────────────────────────────────
ECTS_POOL     = [90, 120, 150, 180, 210, 240, 270, 300, 330, 360]
SEMESTER_POOL = [2, 3, 4, 5, 6, 7, 8, 9, 10]
LANG_POOL     = ["German", "English", "German and English", "French"]
DEGREE_POOL   = [
    "Bachelor of Science (B.Sc.)",
    "Master of Science (M.Sc.)",
    "Bachelor of Arts (B.A.)",
    "Master of Arts (M.A.)",
    "Bachelor of Engineering (B.Eng.)",
    "Master of Engineering (M.Eng.)",
]
START_POOL = ["Winter semester", "Summer semester",
              "Winter and Summer semester", "Spring semester"]


def distractors(correct, pool, n=3):
    others = [x for x in pool if str(x).lower() != str(correct).lower()]
    random.shuffle(others)
    return others[:n]


def shuffle_choices(correct, wrongs):
    opts = [str(correct)] + [str(w) for w in wrongs[:3]]
    random.shuffle(opts)
    letters = ["A", "B", "C", "D"]
    choices = {f"choice_{l}": opts[i] for i, l in enumerate(letters)}
    answer  = letters[opts.index(str(correct))]
    return choices, answer


def make_ref(program, doc_key, fact_key):
    """Build a reference path string: Program → Doc_Type → extracted_facts → field"""
    doc_label = doc_key.replace("_", " ").title()
    return f"{program} → {doc_label} → extracted_facts → {fact_key}"


def make_record(program, doc_key, fact_key, question,
                correct, wrong, evidence, context):
    choices, answer = shuffle_choices(correct, wrong)
    return {
        "id":         uuid.uuid4().hex[:24],
        "domain":     program,
        "sub_domain": doc_key.replace("_", " "),
        "difficulty": "hard"   if len(context) > 20000 else
                      "medium" if len(context) > 5000  else "easy",
        "length":     "long"   if len(context) > 8000  else "short",
        "question":   question,
        **choices,
        "answer":     answer,
        "context":    context,
        "references": [make_ref(program, doc_key, fact_key)],
        "evidence":   evidence,
    }


# ── One question builder per fact type ───────────────────────

def q_ects(program, doc_key, facts, context):
    val = facts.get("ects")
    if not val:
        return None
    wrong = distractors(val, [x for x in ECTS_POOL if x != val])
    q = (f"According to the document, how many ECTS credits are "
         f"required to complete the {program} program?")
    evidence = f"The document states {val} ECTS credits are required."
    return make_record(program, doc_key, "ects", q,
                       f"{val} ECTS", [f"{w} ECTS" for w in wrong],
                       evidence, context)


def q_semesters(program, doc_key, facts, context):
    val = facts.get("duration_semesters")
    if not val:
        return None
    wrong = distractors(val, [x for x in SEMESTER_POOL if x != val])
    q = (f"What is the standard duration (Regelstudienzeit) of the "
         f"{program} program as stated in the document?")
    evidence = f"The document states the standard duration is {val} semesters."
    return make_record(program, doc_key, "duration_semesters", q,
                       f"{val} semesters", [f"{w} semesters" for w in wrong],
                       evidence, context)


def q_degree(program, doc_key, facts, context):
    val = facts.get("degree")
    if not val:
        return None
    wrong = distractors(val, [d for d in DEGREE_POOL if d != val])
    q = f"What academic degree is awarded upon completion of the {program} program?"
    evidence = f"The document states the awarded degree is {val}."
    return make_record(program, doc_key, "degree", q, val, wrong, evidence, context)


def q_language(program, doc_key, facts, context):
    val = facts.get("language")
    if not val:
        return None
    wrong = distractors(val, [l for l in LANG_POOL if l != val])
    q = f"What is the language of instruction for the {program} program?"
    evidence = f"The document states the language of instruction is {val}."
    return make_record(program, doc_key, "language", q, val, wrong, evidence, context)


def q_start(program, doc_key, facts, context):
    val = facts.get("start_semester")
    if not val:
        return None
    wrong = distractors(val, [s for s in START_POOL if s != val])
    q = f"In which semester does the {program} program begin?"
    evidence = f"The document states the program begins in the {val}."
    return make_record(program, doc_key, "start_semester", q, val, wrong, evidence, context)


def q_deadline(program, doc_key, facts, context):
    val = facts.get("application_deadline")
    if not val:
        return None
    # Deadline distractors: nearby dates
    wrong = ["15. June", "1. March", "31. October"]
    wrong = [w for w in wrong if w != val][:3]
    q = f"What is the application deadline for the {program} program?"
    evidence = f"The document states the application deadline is {val}."
    return make_record(program, doc_key, "application_deadline",
                       q, val, wrong, evidence, context)


BUILDERS = [q_ects, q_semesters, q_degree, q_language, q_start, q_deadline]


# ── Main ──────────────────────────────────────────────────────

def main():
    random.seed(42)

    # Find all _document.json files
    pattern = os.path.join(BENCHMARK_ROOT, "*", "*_document.json")
    doc_files = sorted(glob.glob(pattern))

    if not doc_files:
        print("❌  No _document.json files found.")
        print("    Run build_document_tree.py first.")
        return

    print(f"Found {len(doc_files)} document trees. Building question sets...\n")

    total_questions = 0
    all_records     = []

    for doc_path in doc_files:
        with open(doc_path, "r", encoding="utf-8") as f:
            tree = json.load(f)

        program  = tree.get("program", "Unknown")
        folder   = os.path.dirname(doc_path)
        print(f"📂  {program}")

        prog_records = []

        # Iterate over H2 nodes (document types)
        for doc_key, doc_node in tree.items():
            if doc_key in ("program", "total_documents"):
                continue
            if not isinstance(doc_node, dict):
                continue

            facts   = doc_node.get("extracted_facts", {})
            context = doc_node.get("content", "")
            source  = doc_node.get("source_file", "")

            if not facts or not context:
                continue

            # Try each question builder
            for builder in BUILDERS:
                rec = builder(program, doc_key, facts, context)
                if rec:
                    rec["source_file"] = source
                    prog_records.append(rec)
                    all_records.append(rec)
                    print(f"    ✅  [{doc_key}] {rec['question'][:65]}...")
                    break   # one question per document

        if not prog_records:
            print(f"    ⚠️  No questions generated")
            continue

        # Save JSONL for this program
        jsonl_path = os.path.join(folder, f"{clean_filename(program)}_questions.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in prog_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        total_questions += len(prog_records)
        print(f"    📄  Saved {len(prog_records)} questions → {jsonl_path}\n")

    # Master JSONL with everything
    master_path = os.path.join(BENCHMARK_ROOT, "hhn_questions_all.jsonl")
    with open(master_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    easy   = sum(1 for r in all_records if r["difficulty"] == "easy")
    medium = sum(1 for r in all_records if r["difficulty"] == "medium")
    hard   = sum(1 for r in all_records if r["difficulty"] == "hard")

    print(f"{'='*60}")
    print(f"✅  Done!")
    print(f"   Total questions     : {total_questions}")
    print(f"   Difficulty split    : easy={easy}  medium={medium}  hard={hard}")
    print(f"   Per-program JSONL   : {BENCHMARK_ROOT}/<Program>/<Program>_questions.jsonl")
    print(f"   Master JSONL        : {master_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
