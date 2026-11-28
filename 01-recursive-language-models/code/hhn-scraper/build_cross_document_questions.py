"""
build_cross_document_questions.py

Generates HARDER cross-document questions requiring reasoning
across MULTIPLE program documents simultaneously.

4 types (increasing difficulty):
  Type 1 — Comparison  : 2 specific programs compared         O(1)
  Type 2 — Filtering   : scan all programs for a property     O(N)
  Type 3 — Ranking     : find max/min across all programs     O(N)
  Type 4 — Multi-hop   : combine 2+ facts across programs     O(N^2)

Output:
  data/benchmark/hhn_crossdoc_questions.jsonl
  data/benchmark/hhn_crossdoc_type1.jsonl  ...type4.jsonl
"""

import os, json, uuid, glob, random
from itertools import combinations
from collections import Counter
from utils import create_folder

BENCHMARK_ROOT = "data/benchmark"


# ── Helpers ───────────────────────────────────────────────────

def load_all_trees():
    trees = {}
    for path in sorted(glob.glob(os.path.join(BENCHMARK_ROOT, "*", "*_document.json"))):
        with open(path, "r", encoding="utf-8") as f:
            tree = json.load(f)
        p = tree.get("program", "")
        if p:
            trees[p] = tree
    return trees


def get_facts(tree):
    """Return {fact_key: (value, doc_key)} from all document nodes."""
    facts = {}
    for key, node in tree.items():
        if key in ("program", "total_documents") or not isinstance(node, dict):
            continue
        for k, v in node.get("extracted_facts", {}).items():
            if k not in facts:
                facts[k] = (v, key)
    return facts


def flat_facts(tree):
    return {k: v for k, (v, _) in get_facts(tree).items()}


def make_corpus(trees):
    """One structured line per program — OOLONG-style context."""
    lines = []
    for program, tree in trees.items():
        f = flat_facts(tree)
        parts = [f"Program: {program}"]
        for key, label in [("degree","Degree"),("ects","ECTS"),
                            ("duration_semesters","Semesters"),
                            ("language","Language"),("start_semester","Start")]:
            if key in f:
                parts.append(f"{label}: {f[key]}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def ref(program, tree, fact_key):
    facts = get_facts(tree)
    doc_key = facts[fact_key][1] if fact_key in facts else "unknown"
    return f"{program} → {doc_key.replace('_',' ').title()} → extracted_facts → {fact_key}"


def shuffle_and_pack(correct, wrongs, q_type, question, context, refs, evidence):
    # Ensure at least 3 distractors — pad with fallbacks if needed
    fallback = ["None of the above", "Information not available", "Cannot be determined"]
    wrongs = list(wrongs)
    for fb in fallback:
        if len(wrongs) >= 3:
            break
        if fb != str(correct):
            wrongs.append(fb)

    opts = [str(correct)] + [str(w) for w in wrongs[:3]]
    random.shuffle(opts)
    letters = ["A", "B", "C", "D"]
    choices = {f"choice_{l}": opts[i] for i, l in enumerate(letters)}
    answer  = letters[opts.index(str(correct))]
    return {
        "id":         uuid.uuid4().hex[:24],
        "domain":     "HHN Cross-Document",
        "sub_domain": f"Type {q_type}",
        "difficulty": "hard",
        "length":     "long",
        "question":   question,
        **choices,
        "answer":     answer,
        "context":    context,
        "references": refs,
        "evidence":   evidence,
    }


# ── Type 1: Comparison ────────────────────────────────────────

def type1_comparison(trees, corpus):
    records  = []
    programs = list(trees.keys())
    all_f    = {p: flat_facts(trees[p]) for p in programs}

    # ECTS comparison pairs
    ects_p = [p for p in programs if "ects" in all_f[p]]
    pairs  = list(combinations(ects_p, 2))
    random.shuffle(pairs)
    for p1, p2 in pairs[:15]:
        e1, e2 = all_f[p1]["ects"], all_f[p2]["ects"]
        if e1 == e2:
            continue
        correct = p1 if e1 > e2 else p2
        wrong   = p2 if correct == p1 else p1
        records.append(shuffle_and_pack(
            correct,
            [wrong, "Both require the same", "Information not available"],
            1,
            f"Which program requires more ECTS credits: '{p1}' or '{p2}'?",
            corpus,
            [ref(p1, trees[p1], "ects"), ref(p2, trees[p2], "ects")],
            f"{p1} requires {e1} ECTS. {p2} requires {e2} ECTS."
        ))

    # Semester comparison pairs
    sem_p = [p for p in programs if "duration_semesters" in all_f[p]]
    pairs  = list(combinations(sem_p, 2))
    random.shuffle(pairs)
    for p1, p2 in pairs[:15]:
        s1, s2 = all_f[p1]["duration_semesters"], all_f[p2]["duration_semesters"]
        if s1 == s2:
            continue
        correct = p1 if s1 > s2 else p2
        wrong   = p2 if correct == p1 else p1
        records.append(shuffle_and_pack(
            correct,
            [wrong, "Both have equal duration", "Information not available"],
            1,
            f"Which program has a longer standard duration: '{p1}' or '{p2}'?",
            corpus,
            [ref(p1, trees[p1], "duration_semesters"),
             ref(p2, trees[p2], "duration_semesters")],
            f"{p1} lasts {s1} semesters. {p2} lasts {s2} semesters."
        ))

    return records


# ── Type 2: Filtering ─────────────────────────────────────────

def type2_filtering(trees, corpus):
    records = []
    all_f   = {p: flat_facts(trees[p]) for p in trees}

    # Count by degree
    deg_counts = Counter(f.get("degree") for f in all_f.values() if f.get("degree"))
    for degree, count in deg_counts.most_common(5):
        wrong = [str(w) for w in [count-1, count+1, count+3, count-3]
                 if w > 0 and w != count]
        records.append(shuffle_and_pack(
            str(count), wrong, 2,
            f"How many HHN programs award the degree '{degree}'?",
            corpus,
            ["All programs → extracted_facts → degree"],
            f"Scanning all programs: {count} award '{degree}'."
        ))

    # Count winter starts
    w = sum(1 for f in all_f.values() if "Winter" in str(f.get("start_semester", "")))
    if w:
        wrong = [str(x) for x in [w-2, w+2, w+5] if x > 0 and x != w]
        records.append(shuffle_and_pack(
            str(w), wrong, 2,
            "How many HHN programs start in the Winter semester?",
            corpus,
            ["All programs → extracted_facts → start_semester"],
            f"{w} programs have Winter semester as their start."
        ))

    # Count German-language
    g = sum(1 for f in all_f.values() if "German" in str(f.get("language", "")))
    if g:
        wrong = [str(x) for x in [g-3, g+3, g-7] if x > 0 and x != g]
        records.append(shuffle_and_pack(
            str(g), wrong, 2,
            "How many HHN programs are taught fully or partially in German?",
            corpus,
            ["All programs → extracted_facts → language"],
            f"{g} programs list German as their language of instruction."
        ))

    # Count programs with >6 semesters
    long_p = sum(1 for f in all_f.values() if f.get("duration_semesters", 0) > 6)
    if long_p:
        wrong = [str(x) for x in [long_p-2, long_p+2, long_p+4] if x > 0 and x != long_p]
        records.append(shuffle_and_pack(
            str(long_p), wrong, 2,
            "How many HHN programs have a standard duration of more than 6 semesters?",
            corpus,
            ["All programs → extracted_facts → duration_semesters"],
            f"{long_p} programs have a duration > 6 semesters."
        ))

    return records


# ── Type 3: Ranking ───────────────────────────────────────────

def type3_ranking(trees, corpus):
    records = []
    all_f   = {p: flat_facts(trees[p]) for p in trees}

    # Most ECTS
    ects_map = {p: f["ects"] for p, f in all_f.items() if "ects" in f}
    if ects_map:
        top  = max(ects_map, key=lambda p: ects_map[p])
        rest = sorted(ects_map, key=lambda p: ects_map[p], reverse=True)[1:4]
        records.append(shuffle_and_pack(
            top, rest, 3,
            "Which HHN program requires the most ECTS credits?",
            corpus,
            [ref(top, trees[top], "ects")],
            f"{top} requires {ects_map[top]} ECTS — the highest."
        ))

    # Fewest ECTS
    if ects_map:
        bot  = min(ects_map, key=lambda p: ects_map[p])
        rest = [p for p in sorted(ects_map, key=lambda p: ects_map[p]) if p != bot][:3]
        records.append(shuffle_and_pack(
            bot, rest, 3,
            "Which HHN program requires the fewest ECTS credits?",
            corpus,
            [ref(bot, trees[bot], "ects")],
            f"{bot} requires only {ects_map[bot]} ECTS — the fewest."
        ))

    # Longest duration
    sem_map = {p: f["duration_semesters"] for p, f in all_f.items()
               if "duration_semesters" in f}
    if sem_map:
        top  = max(sem_map, key=lambda p: sem_map[p])
        rest = sorted(sem_map, key=lambda p: sem_map[p], reverse=True)[1:4]
        records.append(shuffle_and_pack(
            top, rest, 3,
            "Which HHN program has the longest standard duration?",
            corpus,
            [ref(top, trees[top], "duration_semesters")],
            f"{top} lasts {sem_map[top]} semesters — the longest."
        ))

    # Shortest duration
    if sem_map:
        bot  = min(sem_map, key=lambda p: sem_map[p])
        rest = [p for p in sorted(sem_map, key=lambda p: sem_map[p]) if p != bot][:3]
        records.append(shuffle_and_pack(
            bot, rest, 3,
            "Which HHN program has the shortest standard duration?",
            corpus,
            [ref(bot, trees[bot], "duration_semesters")],
            f"{bot} lasts only {sem_map[bot]} semesters — the shortest."
        ))

    return records


# ── Type 4: Multi-hop ─────────────────────────────────────────

def type4_multihop(trees, corpus):
    records = []
    all_f   = {p: flat_facts(trees[p]) for p in trees}

    # Most ECTS among English-language programs
    en_ects = {p: f["ects"] for p, f in all_f.items()
               if f.get("language") == "English" and "ects" in f}
    if en_ects:
        top  = max(en_ects, key=lambda p: en_ects[p])
        rest = sorted(en_ects, key=lambda p: en_ects[p], reverse=True)[1:4]
        records.append(shuffle_and_pack(
            top, rest, 4,
            "Among HHN programs taught entirely in English, which requires the most ECTS?",
            corpus,
            [ref(top, trees[top], "ects"), ref(top, trees[top], "language")],
            f"English-language programs: {top} requires {en_ects[top]} ECTS — the most."
        ))

    # Among 7-semester programs, most ECTS
    s7_ects = {p: f.get("ects", 0) for p, f in all_f.items()
               if f.get("duration_semesters") == 7 and "ects" in f}
    if s7_ects:
        top  = max(s7_ects, key=lambda p: s7_ects[p])
        rest = sorted(s7_ects, key=lambda p: s7_ects[p], reverse=True)[1:4]
        records.append(shuffle_and_pack(
            top, rest, 4,
            "Among all 7-semester HHN programs, which requires the most ECTS credits?",
            corpus,
            [ref(top, trees[top], "ects"),
             ref(top, trees[top], "duration_semesters")],
            f"7-semester programs: {top} requires {s7_ects[top]} ECTS."
        ))

    # Count programs with >200 ECTS AND winter start
    match = [p for p, f in all_f.items()
             if f.get("ects", 0) > 200 and "Winter" in str(f.get("start_semester", ""))]
    if match:
        count = len(match)
        wrong = [str(x) for x in [count-1, count+1, count+3] if x >= 0 and x != count]
        records.append(shuffle_and_pack(
            str(count), wrong, 4,
            "How many HHN programs require more than 200 ECTS AND start in Winter semester?",
            corpus,
            ["All programs → extracted_facts → ects",
             "All programs → extracted_facts → start_semester"],
            f"{count} programs have >200 ECTS and start in Winter: "
            f"{', '.join(match[:3])}{'...' if len(match) > 3 else ''}."
        ))

    # Fewest ECTS among German-language programs
    de_ects = {p: f["ects"] for p, f in all_f.items()
               if "German" in str(f.get("language", "")) and "ects" in f}
    if de_ects:
        bot  = min(de_ects, key=lambda p: de_ects[p])
        rest = [p for p in sorted(de_ects, key=lambda p: de_ects[p]) if p != bot][:3]
        records.append(shuffle_and_pack(
            bot, rest, 4,
            "Among German-language HHN programs, which requires the fewest ECTS credits?",
            corpus,
            [ref(bot, trees[bot], "ects"), ref(bot, trees[bot], "language")],
            f"German-language programs: {bot} requires only {de_ects[bot]} ECTS."
        ))

    return records


# ── Main ──────────────────────────────────────────────────────

def main():
    random.seed(42)
    create_folder(BENCHMARK_ROOT)

    print("Loading document trees...")
    trees = load_all_trees()
    if not trees:
        print("No trees found. Run build_document_tree.py first.")
        return
    print(f"  {len(trees)} program trees loaded\n")

    corpus = make_corpus(trees)

    builders = [
        (1, "Comparison", type1_comparison),
        (2, "Filtering",  type2_filtering),
        (3, "Ranking",    type3_ranking),
        (4, "Multi-hop",  type4_multihop),
    ]

    all_records = []
    type_counts = {}

    for q_type, name, fn in builders:
        print(f"Building Type {q_type} — {name}...")
        recs = fn(trees, corpus)
        type_counts[q_type] = len(recs)
        all_records.extend(recs)
        path = os.path.join(BENCHMARK_ROOT, f"hhn_crossdoc_type{q_type}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {len(recs)} questions → {path}\n")

    combined = os.path.join(BENCHMARK_ROOT, "hhn_crossdoc_questions.jsonl")
    with open(combined, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{'='*60}")
    print(f"Done!")
    for q_type, name, _ in builders:
        print(f"   Type {q_type} {name:<12}: {type_counts[q_type]} questions")
    print(f"   Total               : {len(all_records)} questions")
    print(f"   Combined → {combined}")
    print(f"{'='*60}")
    print(f"\nNow run: python rlm_adapter.py")


if __name__ == "__main__":
    main()
