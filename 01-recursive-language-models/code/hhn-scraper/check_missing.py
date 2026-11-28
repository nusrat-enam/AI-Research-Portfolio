# check_missing.py
import pandas as pd

df = pd.read_csv("data/csv/heilbronn_data.csv")
scraped = set(df["Program"].str.strip().unique())

print(f"Programs in CSV: {len(scraped)}")
print(f"\nMissing programs (no docs downloaded):")
# We know there are 63 total, check against the PDF folders
import os
pdf_folders = set(os.listdir("data/pdfs"))
csv_programs = set(p.replace(" ", "_") for p in scraped)

for folder in sorted(pdf_folders):
    if folder not in csv_programs:
        print(f"  ❌  {folder}")