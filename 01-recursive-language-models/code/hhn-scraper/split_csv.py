# split_csv.py
import pandas as pd
import os

df = pd.read_csv("data/csv/heilbronn_data.csv")

for program_name, group in df.groupby("Program"):
    # Clean folder name
    folder_name = program_name.strip().replace(" ", "_").replace("/", "_")
    folder = f"data/csv/{folder_name}"
    os.makedirs(folder, exist_ok=True)

    csv_path = f"{folder}/{folder_name}.csv"
    group.to_csv(csv_path, index=False)
    print(f"✅  {program_name} → {csv_path} ({len(group)} docs)")

print(f"\nDone! {df['Program'].nunique()} CSV files created.")
