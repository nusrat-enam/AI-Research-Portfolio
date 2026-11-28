"""
rlm_adapter.py

Formats HHN benchmark data for the RLMs evaluation framework
(https://github.com/alexzhang13/rlm).

Maps HHN question types to RLMs task styles:
  Single-doc questions  → LongBench-v2 style (multiple choice)
  Cross-doc Type 2 & 3  → OOLONG style      (aggregation over entries)
  Cross-doc Type 1 & 4  → BrowseComp style  (multi-hop reasoning)

Output:
  data/rlm_tasks/hhn_longbench.jsonl   ← single-doc, LongBench-v2 format
  data/rlm_tasks/hhn_oolong.jsonl      ← cross-doc aggregation, OOLONG format
  data/rlm_tasks/hhn_browsecomp.jsonl  ← cross-doc multi-hop, BrowseComp format
"""

import os
import json
import glob
from utils import create_folder

BENCHMARK_ROOT = "data/benchmark"
RLM_TASKS_DIR  = "data/rlm_tasks"


# ── Loaders ───────────────────────────────────────────────────

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Format converters ─────────────────────────────────────────

def to_longbench_format(record):
    """
    LongBench-v2 style: multiple choice QA over a single document.
    The RLM receives the full document as context and must pick A/B/C/D.
    Complexity: O(1) — only one document to read.
    """
    return {
        "id":          record["id"],
        "input":       record["context"],
        "question":    record["question"],
        "options":     [
            record["choice_A"],
            record["choice_B"],
            record["choice_C"],
            record["choice_D"],
        ],
        "answer":      record["answer"],
        "difficulty":  record["difficulty"],
        "length":      record["length"],
        "domain":      record["domain"],
        "sub_domain":  record["sub_domain"],
        "source_file": record.get("source_file", ""),
        # RLM prompt instruction
        "prompt":      (
            f"{record['context']}\n\n"
            f"Question: {record['question']}\n"
            f"A) {record['choice_A']}\n"
            f"B) {record['choice_B']}\n"
            f"C) {record['choice_C']}\n"
            f"D) {record['choice_D']}\n\n"
            "Answer with exactly one letter: A, B, C, or D."
        ),
    }


def to_oolong_format(record):
    """
    OOLONG style: aggregation over all program entries.
    The RLM receives all programs as structured entries (one per line)
    and must aggregate/count/filter to find the answer.
    Complexity: O(N) — must process every line.
    """
    return {
        "id":         record["id"],
        "input":      record["context"],   # all programs, one per line
        "question":   record["question"],
        "options":    [
            record["choice_A"],
            record["choice_B"],
            record["choice_C"],
            record["choice_D"],
        ],
        "answer":     record["answer"],
        "difficulty": "hard",
        "length":     "long",
        "domain":     "HHN Aggregation",
        "references": record.get("references", []),
        "evidence":   record.get("evidence", ""),
        # RLM prompt instruction (OOLONG-style)
        "prompt":     (
            "The following lines contain information about HHN study programs, "
            "one per line. Each line follows the format:\n"
            "Program: <name> | Degree: <degree> | ECTS: <n> | "
            "Semesters: <n> | Language: <lang> | Start: <semester>\n\n"
            f"{record['context']}\n\n"
            f"Question: {record['question']}\n"
            f"A) {record['choice_A']}\n"
            f"B) {record['choice_B']}\n"
            f"C) {record['choice_C']}\n"
            f"D) {record['choice_D']}\n\n"
            "Do NOT estimate or guess. Process every line above to find the correct answer.\n"
            "Answer with exactly one letter: A, B, C, or D."
        ),
    }


def to_browsecomp_format(record):
    """
    BrowseComp style: multi-hop reasoning across multiple documents.
    The RLM must identify relevant programs, retrieve their facts,
    and combine them to answer.
    Complexity: O(N) to O(N²) — may require comparing pairs.
    """
    return {
        "id":         record["id"],
        "input":      record["context"],
        "question":   record["question"],
        "options":    [
            record["choice_A"],
            record["choice_B"],
            record["choice_C"],
            record["choice_D"],
        ],
        "answer":     record["answer"],
        "difficulty": "hard",
        "length":     "long",
        "domain":     "HHN Multi-hop",
        "references": record.get("references", []),
        "evidence":   record.get("evidence", ""),
        # RLM prompt instruction (BrowseComp-style)
        "prompt":     (
            "You are given a structured corpus of HHN study program data. "
            "Each line contains key facts about one program.\n\n"
            f"{record['context']}\n\n"
            f"Question: {record['question']}\n"
            "This question requires combining information from multiple programs.\n\n"
            f"A) {record['choice_A']}\n"
            f"B) {record['choice_B']}\n"
            f"C) {record['choice_C']}\n"
            f"D) {record['choice_D']}\n\n"
            "Read all entries carefully and reason step by step.\n"
            "Answer with exactly one letter: A, B, C, or D."
        ),
    }


# ── Main ──────────────────────────────────────────────────────

def main():
    create_folder(RLM_TASKS_DIR)

    # ── LongBench-v2 format (single-doc questions) ────────────
    single_doc_src = os.path.join(BENCHMARK_ROOT, "hhn_questions_all.jsonl")
    longbench_out  = os.path.join(RLM_TASKS_DIR,  "hhn_longbench.jsonl")

    if os.path.exists(single_doc_src):
        records = load_jsonl(single_doc_src)
        converted = [to_longbench_format(r) for r in records]
        with open(longbench_out, "w", encoding="utf-8") as f:
            for r in converted:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"✅  LongBench-v2 : {len(converted)} questions → {longbench_out}")
    else:
        print(f"⚠️  Not found: {single_doc_src}  (run build_question_set.py first)")

    # ── OOLONG format (Type 2 & 3 — filtering + ranking) ─────
    oolong_srcs = [
        os.path.join(BENCHMARK_ROOT, "hhn_crossdoc_type2.jsonl"),
        os.path.join(BENCHMARK_ROOT, "hhn_crossdoc_type3.jsonl"),
    ]
    oolong_out = os.path.join(RLM_TASKS_DIR, "hhn_oolong.jsonl")
    oolong_recs = []
    for src in oolong_srcs:
        if os.path.exists(src):
            oolong_recs.extend(load_jsonl(src))

    if oolong_recs:
        converted = [to_oolong_format(r) for r in oolong_recs]
        with open(oolong_out, "w", encoding="utf-8") as f:
            for r in converted:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"✅  OOLONG       : {len(converted)} questions → {oolong_out}")
    else:
        print(f"⚠️  Cross-doc files not found  (run build_cross_document_questions.py first)")

    # ── BrowseComp format (Type 1 & 4 — comparison + multihop)
    browsecomp_srcs = [
        os.path.join(BENCHMARK_ROOT, "hhn_crossdoc_type1.jsonl"),
        os.path.join(BENCHMARK_ROOT, "hhn_crossdoc_type4.jsonl"),
    ]
    browsecomp_out  = os.path.join(RLM_TASKS_DIR, "hhn_browsecomp.jsonl")
    bc_recs = []
    for src in browsecomp_srcs:
        if os.path.exists(src):
            bc_recs.extend(load_jsonl(src))

    if bc_recs:
        converted = [to_browsecomp_format(r) for r in bc_recs]
        with open(browsecomp_out, "w", encoding="utf-8") as f:
            for r in converted:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"✅  BrowseComp   : {len(converted)} questions → {browsecomp_out}")
    else:
        print(f"⚠️  Cross-doc files not found  (run build_cross_document_questions.py first)")

    # ── Summary ───────────────────────────────────────────────
    longbench_n  = len(load_jsonl(longbench_out))  if os.path.exists(longbench_out)  else 0
    oolong_n     = len(load_jsonl(oolong_out))     if os.path.exists(oolong_out)     else 0
    browsecomp_n = len(load_jsonl(browsecomp_out)) if os.path.exists(browsecomp_out) else 0

    print(f"\n{'='*60}")
    print(f"✅  RLMs Integration Complete!")
    print(f"\n   Task            | Questions | Complexity | Format")
    print(f"   ─────────────────────────────────────────────────")
    print(f"   LongBench-v2    | {longbench_n:<9} | O(1)       | Multiple choice, single doc")
    print(f"   OOLONG          | {oolong_n:<9} | O(N)       | Aggregation over all programs")
    print(f"   BrowseComp      | {browsecomp_n:<9} | O(N²)      | Multi-hop across programs")
    print(f"   ─────────────────────────────────────────────────")
    print(f"   Total           | {longbench_n+oolong_n+browsecomp_n}")
    print(f"\n   Output folder: {RLM_TASKS_DIR}/")
    print(f"\n   To run with RLMs framework:")
    print(f"   git clone https://github.com/alexzhang13/rlm")
    print(f"   cd rlm")
    print(f"   # Copy data/rlm_tasks/ into the rlm/ tasks directory")
    print(f"   # Use hhn_longbench.jsonl  → equivalent to CodeQA task")
    print(f"   # Use hhn_oolong.jsonl     → equivalent to OOLONG task")
    print(f"   # Use hhn_browsecomp.jsonl → equivalent to BrowseComp+ task")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
