import requests
from utils import clean_filename, create_folder

SCRIVITO_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.hs-heilbronn.de/",
}


def download_pdf(url, program_name, doc_type):
    folder = f"data/pdfs/{clean_filename(program_name)}/{clean_filename(doc_type)}"
    create_folder(folder)

    filename = url.split("/")[-1]
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    filepath = f"{folder}/{filename}"

    try:
        r = requests.get(url, headers=SCRIVITO_HEADERS, timeout=30, allow_redirects=True)

        if r.status_code != 200:
            print(f"  ⚠️  HTTP {r.status_code} — skipping {url}")
            return None

        content_type = r.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and "octet-stream" not in content_type.lower():
            print(f"  ⚠️  Unexpected content type '{content_type}' — skipping {url}")
            return None

        with open(filepath, "wb") as f:
            f.write(r.content)

        print(f"  ✅  Saved → {filepath}")
        return filepath

    except Exception as e:
        print(f"  ❌  Failed {url}: {e}")
        return None
