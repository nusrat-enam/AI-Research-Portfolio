# check.py
import pandas as pd
import os

df = pd.read_csv("data/csv/heilbronn_data.csv")

total = len(df)
saved = df["Local Path"].notna().sum()
failed = df["Local Path"].isna().sum()

print(f"Total documents found : {total}")
print(f"✅ Successfully saved  : {saved}")
print(f"❌ Failed (no file)    : {failed}")

if failed > 0:
    print(f"\nFailed downloads:")
    failed_df = df[df["Local Path"].isna()]
    for _, row in failed_df.iterrows():
        print(f"  [{row['Document Type']}] {row['Program']} — {row['PDF URL']}")

# Also verify files actually exist on disk
print(f"\nVerifying files on disk...")
missing_on_disk = []
for _, row in df[df["Local Path"].notna()].iterrows():
    if not os.path.exists(row["Local Path"]):
        missing_on_disk.append(row["Local Path"])

if missing_on_disk:
    print(f"⚠️  {len(missing_on_disk)} files listed in CSV but missing from disk:")
    for p in missing_on_disk:
        print(f"  {p}")
else:
    print(f"✅ All {saved} files confirmed on disk!")
