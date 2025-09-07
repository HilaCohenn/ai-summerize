# AI PDF Summarizer

Simple, portfolio-ready tool that summarizes a PDF into a clean Markdown report using an LLM (default: OpenAI).

## 1) Prerequisites
- Python 3.10+
- An OpenAI API key (create a `.env` file with `OPENAI_API_KEY=...`)

## 2) Setup
```bash
# create a project folder and a virtual environment
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\activate

pip install -r requirements.txt

# Replace in .env with your key
# OPENAI_API_KEY=sk-...
```

## 3) Run
```bash
python pdf_summarizer.py --input path/to/file.pdf --output summary.md --lang he --model gpt-4o-mini --redact
```

Common flags:
- `--lang [he|en]` choose Hebrew or English
- `--section-style [brief|detailed]` pick the section layout
- `--redact` enable basic PII redaction (email/URL/phone)
- `--max-chars` control chunk size (advanced)
- `--temperature` tune creativity (default 0.2)

## 4) Output
- A Markdown file with sections (Overview, Key Takeaways, etc.).
- Console shows runtime metrics and rough "minutes saved" vs. manual summarizing.

## 5) Notes on Privacy
- Redaction happens locally before sending text to the LLM.
- Never include sensitive keys or secrets in the PDF itself.
- Principle of least privilege: keep `.env` local; do not commit it.

## 6) Troubleshooting
- If you see `Missing OPENAI_API_KEY`, create `.env` with your key.
- If extraction fails for some pages, text may be empty for those; consider OCR first (e.g., `ocrmypdf`).

## 7) Optional improvements
- Add a simple Streamlit UI.
- Log chunk-level summaries to `summaries/` for debugging.
- Support other providers via OpenAI-compatible endpoints.
