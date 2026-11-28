import os
import pandas as pd
from scraper import get_program_links, extract_documents
from downloader import download_pdf
from tqdm import tqdm


def main():
    # Ensure output folders exist
    os.makedirs("data/csv", exist_ok=True)
    os.makedirs("data/pdfs", exist_ok=True)

    all_data = []

    # get_program_links() now returns full program objects via the Scrivito API
    programs = get_program_links()
    print(f"Found {len(programs)} programs\n")

    for program in tqdm(programs):
        try:
            docs = extract_documents(program)
            for doc in docs:
                path = download_pdf(
                    doc["PDF URL"],
                    doc["Program"],
                    doc["Document Type"],
                )
                doc["Local Path"] = path
                all_data.append(doc)
        except Exception as e:
            name = program.get("title", ["", "Unknown"])[1] if isinstance(program.get("title"), list) else "Unknown"
            print(f"  ❌  Error processing '{name}': {e}")

    if all_data:
        df = pd.DataFrame(all_data)
        df.drop_duplicates(inplace=True)
        df.to_csv("data/csv/heilbronn_data.csv", index=False)
        print(f"\n✅ Done! {len(df)} documents saved.")
        print(f"   CSV → data/csv/heilbronn_data.csv")
        print(f"   PDFs → data/pdfs/")
    else:
        print("\n⚠️  No documents found.")


if __name__ == "__main__":
    main()
