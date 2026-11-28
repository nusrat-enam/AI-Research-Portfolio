# 🎓 Heilbronn Scraper

A Python scraper that collects all study program documents (PDFs) from [Hochschule Heilbronn](https://www.hs-heilbronn.de) using the Scrivito CMS API — no browser required.

It fetches **63 study programs** and downloads their associated PDFs (Module Handbooks, Study Regulations, Factsheets, etc.) organized by program and document type, and exports a CSV summary.

---

## 📁 Project Structure

```
heilbronn_scraper/
├── main.py          # Entry point — runs the full scraper
├── scraper.py       # Fetches programs and documents via Scrivito API
├── downloader.py    # Downloads PDFs from cdn.hs-heilbronn.de
├── config.py        # Document type keyword mappings
├── utils.py         # Helper functions (clean filenames, create folders)
├── requirements.txt # Python dependencies
└── data/            # Output folder (auto-created, not tracked by git)
    ├── csv/
    │   └── heilbronn_data.csv
    └── pdfs/
        └── <Program_Name>/
            └── <Document_Type>/
                └── document.pdf
```

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Research-Portfolio.git
cd AI-Research-Portfolio/01-recursive-language-models/code/hhn-scraper
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Requirements: `requests`, `pandas`, `tqdm`

---

## 🚀 How to Run

```bash
python main.py
```

That's it! The scraper will:

1. ✅ Connect to the Scrivito CMS API and fetch all 63 German study programs
2. ✅ Extract all PDF document links from each program
3. ✅ Download each PDF into an organized folder structure
4. ✅ Save a CSV summary of all documents

**Expected output:**
```
✅ Found 63 programs via Scrivito API
Found 63 programs

  2%|▋ | 1/63 [00:01<01:45]  ✅  Saved → data/pdfs/Angewandte_Informatik/Module_Handbook/...
  ...
100%|███████████████████████| 63/63 [01:53<00:00]

✅ Done! 325 documents saved.
   CSV → data/csv/heilbronn_data.csv
   PDFs → data/pdfs/
```

---

## ✅ Verify Downloads

After running, check everything saved correctly:

```bash
python check.py
```

Expected output:
```
Total documents found : 325
✅ Successfully saved  : 325
❌ Failed (no file)    : 0
✅ All 325 files confirmed on disk!
```

---

## 📊 Output

| File | Description |
|------|-------------|
| `data/csv/heilbronn_data.csv` | CSV with all documents: Program, Document Type, Title, PDF URL, Local Path |
| `data/pdfs/<Program>/<Type>/` | Downloaded PDFs organized by program and document type |

### Document types collected:
- 📘 Module Handbook
- 📋 Study Regulations
- 📄 Factsheet
- 🗂 Registration Statute
- 📊 Module Diagram
- 🗓 Study Plan
- 🎓 Admission
- 📎 Other

---

## 🛠 How It Works

The website [hs-heilbronn.de](https://www.hs-heilbronn.de) uses **Scrivito CMS**, which loads all content via a REST API. Instead of using a browser (Selenium/Playwright), this scraper:

1. Calls the Scrivito API directly to get all `CoursePage` objects
2. Parses each program's widget pool to find `LinkWidget` → `Download` objects
3. Resolves blob IDs and constructs CDN download URLs (`cdn.hs-heilbronn.de`)
4. Downloads each PDF with proper headers

This approach is fast, reliable, and requires no browser automation.

---

## 👩‍💻 Author

**Nusrat-Enam Fairin**
📧 nfairin@stud.hs-heilbronn.de
🎓 Hochschule Heilbronn
