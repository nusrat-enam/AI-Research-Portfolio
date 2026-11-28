"""
build_document_tree.py  —  Step 1 of 2

Builds JSON-1: one structured document tree per program.

Structure (mirrors the diagram):
  Program (H1)
    └── Document Type (H2)  e.g. Module_Handbook, Study_Regulations, Factsheet
          └── source_file, doc_title, content, extracted_facts (H3)

Output:
  data/benchmark/<Program>/<Program>_document.json
"""

import os
import re
import json
import pdfplumber
import pandas as pd
from utils import create_folder, clean_filename

# ── Config ────────────────────────────────────────────────────
INPUT_CSV      = "data/csv/heilbronn_data.csv"
BENCHMARK_ROOT = "data/benchmark"
MAX_CONTENT    = 40000   # chars to keep per document

# ── Regex fact extractors ─────────────────────────────────────
RE_ECTS      = re.compile(r'(\d{2,3})\s*ECTS', re.IGNORECASE)
RE_CREDITS2  = re.compile(r'(\d{2,3})\s*Leistungspunkte', re.IGNORECASE)
RE_SEMESTER  = re.compile(r'Regelstudienzeit[:\s]*(\d+)\s*Semester', re.IGNORECASE)
RE_SEMESTER2 = re.compile(r'(\d+)[- ]semestrig', re.IGNORECASE)
RE_SEMESTER3 = re.compile(r'(\d+)\s*Semester\s*Regelstudienzeit', re.IGNORECASE)
RE_BSC       = re.compile(r'\bBachelor\s+of\s+Science\b|\bB\.?\s*Sc\.?\b', re.IGNORECASE)
RE_MSC       = re.compile(r'\bMaster\s+of\s+Science\b|\bM\.?\s*Sc\.?\b', re.IGNORECASE)
RE_BA        = re.compile(r'\bBachelor\s+of\s+Arts\b|\bB\.?\s*A\.?\b')
RE_MA        = re.compile(r'\bMaster\s+of\s+Arts\b|\bM\.?\s*A\.?\b')
RE_BENG      = re.compile(r'\bBachelor\s+of\s+Engineering\b|\bB\.?\s*Eng\.?\b', re.IGNORECASE)
RE_MENG      = re.compile(r'\bMaster\s+of\s+Engineering\b|\bM\.?\s*Eng\.?\b', re.IGNORECASE)
RE_DE_LANG   = re.compile(r'(Unterrichtssprache|language of instruction)[:\s]*(Deutsch|German)', re.IGNORECASE)
RE_EN_LANG   = re.compile(r'(Unterrichtssprache|language of instruction)[:\s]*(Englisch|English)', re.IGNORECASE)
RE_WINTER    = re.compile(r'Wintersemester|winter\s+semester', re.IGNORECASE)
RE_SUMMER    = re.compile(r'Sommersemester|summer\s+semester', re.IGNORECASE)
RE_DEADLINE  = re.compile(r'Bewerbungsschluss[:\s]*(\d{1,2}\.\s*\w+)', re.IGNORECASE)
RE_LOCATION  = re.compile(r'(TechCampus|Campus\s+\w+|Heilbronn|Künzelsau|Schwäbisch\s+Hall)', re.IGNORECASE)


def extract_text(pdf_path):
    parts = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    parts.append(t.strip())
    except Exception:
        pass
    return "\n".join(parts)


def extract_facts(text):
    """Extract all structured facts from PDF text."""
    facts = {}

    # ECTS / Credits
    m = RE_ECTS.search(text) or RE_CREDITS2.search(text)
    if m:
        val = int(m.group(1))
        if 90 <= val <= 360:
            facts["ects"] = val

    # Duration in semesters
    m = RE_SEMESTER.search(text) or RE_SEMESTER2.search(text) or RE_SEMESTER3.search(text)
    if m:
        val = int(m.group(1))
        if 2 <= val <= 10:
            facts["duration_semesters"] = val

    # Degree type
    if RE_MENG.search(text):
        facts["degree"] = "Master of Engineering (M.Eng.)"
    elif RE_MSC.search(text):
        facts["degree"] = "Master of Science (M.Sc.)"
    elif RE_MA.search(text):
        facts["degree"] = "Master of Arts (M.A.)"
    elif RE_BENG.search(text):
        facts["degree"] = "Bachelor of Engineering (B.Eng.)"
    elif RE_BSC.search(text):
        facts["degree"] = "Bachelor of Science (B.Sc.)"
    elif RE_BA.search(text):
        facts["degree"] = "Bachelor of Arts (B.A.)"

    # Language
    has_de = bool(RE_DE_LANG.search(text))
    has_en = bool(RE_EN_LANG.search(text))
    if has_de and has_en:
        facts["language"] = "German and English"
    elif has_de:
        facts["language"] = "German"
    elif has_en:
        facts["language"] = "English"

    # Start semester
    has_w = bool(RE_WINTER.search(text))
    has_s = bool(RE_SUMMER.search(text))
    if has_w and has_s:
        facts["start_semester"] = "Winter and Summer semester"
    elif has_w:
        facts["start_semester"] = "Winter semester"
    elif has_s:
        facts["start_semester"] = "Summer semester"

    # Application deadline
    m = RE_DEADLINE.search(text)
    if m:
        facts["application_deadline"] = m.group(1).strip()

    # Campus / Location
    m = RE_LOCATION.search(text)
    if m:
        facts["location"] = m.group(1).strip()

    return facts


def main():
    create_folder(BENCHMARK_ROOT)

    if not os.path.exists(INPUT_CSV):
        print(f"❌  {INPUT_CSV} not found. Run main.py first.")
        return

    df = pd.read_csv(INPUT_CSV)
    df = df[df["Local Path"].notna()].copy()
    programs = df["Program"].unique()
    print(f"Building document trees for {len(programs)} programs...\n")

    total_docs = 0

    for program in programs:
        group = df[df["Program"] == program]
        print(f"📂  {program}")

        # H1: program node
        tree = {
            "program": program,
            "total_documents": len(group),
        }

        # H2: one node per document type
        for _, row in group.iterrows():
            pdf_path = row["Local Path"]
            doc_type = row["Document Type"]
            title    = row.get("Document Title", "")
            source   = os.path.basename(pdf_path)

            if not os.path.exists(pdf_path):
                continue

            text = extract_text(pdf_path)
            if not text.strip():
                continue

            facts = extract_facts(text)

            # Use doc_type as H2 key (clean for JSON)
            key = doc_type.replace(" ", "_").replace("/", "_")

            # If multiple docs of same type exist, append index
            if key in tree:
                idx = 2
                while f"{key}_{idx}" in tree:
                    idx += 1
                key = f"{key}_{idx}"

            # H3: document details
            tree[key] = {
                "source_file":      source,
                "doc_title":        title,
                "content":          text[:MAX_CONTENT],
                "extracted_facts":  facts,
            }
            total_docs += 1
            print(f"    ✅  [{doc_type}] {source} — {len(facts)} facts extracted")

        # Save JSON-1 for this program
        folder    = os.path.join(BENCHMARK_ROOT, clean_filename(program))
        create_folder(folder)
        json_path = os.path.join(folder, f"{clean_filename(program)}_document.json")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(tree, f, indent=2, ensure_ascii=False)

        print(f"    📄  Saved → {json_path}\n")

    print(f"{'='*60}")
    print(f"✅  Done! Document trees built.")
    print(f"   Programs    : {len(programs)}")
    print(f"   Documents   : {total_docs}")
    print(f"   Output      : {BENCHMARK_ROOT}/<Program>/<Program>_document.json")
    print(f"{'='*60}")
    print(f"\n▶  Now run: python build_question_set.py")


if __name__ == "__main__":
    main()
