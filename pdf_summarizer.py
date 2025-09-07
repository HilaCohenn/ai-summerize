#!/usr/bin/env python3
"""
AI PDF Summarizer (portfolio-ready)

Summarizes a PDF into a clean Markdown report using an LLM (default: OpenAI).
- Extracts text from PDF
- (Optional) Redacts common PII before sending to the model
- Chunks long documents safely
- Produces a structured summary with sections

Usage (after installing requirements and setting an API key):
  python pdf_summarizer.py --input path/to/file.pdf --output summary.md --lang he --redact
"""

import os
import re
import time
import argparse
from typing import List, Tuple
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader
from tqdm import tqdm

# ---- LLM client (OpenAI) ----
# Requires: pip install openai
try:
    from openai import OpenAI
except Exception as e:
    raise SystemExit("openai package not installed. Run: pip install -r requirements.txt")


# -----------------------
# Utility data structures
# -----------------------
@dataclass
class Config:
    input_pdf: Path
    output_md: Path
    lang: str = "he"                 # 'he' / 'en'
    model: str = "gpt-3.5-turbo"     # safe default
    max_chars_per_chunk: int = 2000  # conservative for 3.5
    redact: bool = False
    section_style: str = "brief"     # 'brief' or 'detailed'
    temperature: float = 0.2


# -----------------------
# PDF extraction & chunking
# -----------------------
def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    text = "\n\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, max_chars: int) -> List[str]:
    paras = re.split(r"\n{2,}", text)
    chunks, cur, cur_len = [], [], 0
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if cur_len + len(p) + 2 <= max_chars:
            cur.append(p); cur_len += len(p) + 2
        else:
            if cur:
                chunks.append("\n\n".join(cur))
            cur = [p]; cur_len = len(p)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


# -----------------------
# Basic PII redaction (regex)
# -----------------------
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{3}[-.\s]?\d{4,6}")
URL_RE   = re.compile(r"https?://\S+|www\.\S+")

def redact_pii(text: str) -> str:
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = URL_RE.sub("<URL>", text)
    def _phone_sub(m):
        s = m.group(0)
        digits = re.sub(r"\D", "", s)
        return "<PHONE>" if len(digits) >= 7 else s
    return PHONE_RE.sub(_phone_sub, text)


# -----------------------
# LLM calls
# -----------------------
def make_client() -> OpenAI:
    load_dotenv()  # reads .env if present
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Create a .env file or set the environment variable.")
    return OpenAI(api_key=api_key)


def summarize_chunk(client: OpenAI, cfg: Config, chunk: str, idx: int, total: int) -> str:
    lang_text = "Hebrew" if cfg.lang.lower().startswith("he") else "English"
    sys_prompt = (
        f"You are a precise, security-aware summarizer. "
        f"Write in {lang_text}. "
        f"Return tight, factual summaries without hallucinations. "
        f"If content is missing, say so."
    )
    user_prompt = f"""
Summarize the following part ({idx}/{total}) of a larger PDF.
Return a compact YAML with the keys:
overview: one-paragraph overview
key_points: 6-10 bullet points (short!)
quotes: 1-3 notable quotes (if any, else empty)
open_questions: 2-3 follow-up questions for review

TEXT:
\"\"\"
{chunk}
\"\"\""""
    resp = client.chat.completions.create(
        model=cfg.model,
        temperature=cfg.temperature,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def synthesize_summary(client: OpenAI, cfg: Config, partial_summaries: List[str]) -> str:
    lang_text = "Hebrew" if cfg.lang.lower().startswith("he") else "English"
    sys_prompt = (
        f"You are a senior technical editor. "
        f"Write a clear, structured Markdown summary in {lang_text}. "
        f"Prefer bullet points; be specific; avoid repetition."
    )
    style_line = (
        "Sections: Overview, Key Takeaways, Important Definitions, Notable Quotes, Study Questions, Action Items."
        if cfg.section_style == "detailed"
        else "Sections: TL;DR, Key Points."
    )
    user_prompt = f"""
You are given multiple YAML micro-summaries from chunks of a single PDF.
Consolidate them into ONE cohesive Markdown document.
{style_line}

Rules:
- Do NOT invent facts—only use what's present.
- Merge duplicates; keep the best phrasing.
- Keep it under ~700 words unless the source is very long.

MICRO-SUMMARIES (YAML):
\"\"\"
{os.linesep.join(partial_summaries)}
\"\"\""""
    resp = client.chat.completions.create(
        model=cfg.model,
        temperature=cfg.temperature,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


# -----------------------
# Main pipeline
# -----------------------
def run(cfg: Config) -> Tuple[str, dict]:
    t0 = time.time()

    raw_text = extract_text_from_pdf(cfg.input_pdf)
    if cfg.redact:
        raw_text = redact_pii(raw_text)

    chunks = chunk_text(raw_text, cfg.max_chars_per_chunk)
    client = make_client()

    partial = []
    for i, ch in enumerate(tqdm(chunks, desc="Summarizing chunks", ncols=80), start=1):
        partial.append(summarize_chunk(client, cfg, ch, i, len(chunks)))

    final_md = synthesize_summary(client, cfg, partial)

    # Save
    cfg.output_md.parent.mkdir(parents=True, exist_ok=True)
    cfg.output_md.write_text(final_md, encoding="utf-8")

    elapsed = time.time() - t0

    # naive reading-time estimate for "manual" process (200 wpm baseline)
    words = len(re.findall(r"\w+", raw_text))
    est_minutes_manual = max(5, round(words / 200 * 0.6))  # assume ~60% of reading time is summarizing
    actual_minutes = round(elapsed / 60, 2)
    saved = max(0, est_minutes_manual - actual_minutes)

    metrics = {
        "words_in_pdf_text": words,
        "chunks": len(chunks),
        "runtime_minutes": actual_minutes,
        "estimated_manual_minutes": est_minutes_manual,
        "approx_minutes_saved": saved,
    }
    return final_md, metrics


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Summarize a PDF into Markdown using an LLM.")
    p.add_argument("--input", required=True, help="Path to input PDF")
    p.add_argument("--output", default="summary.md", help="Path to output Markdown file")
    p.add_argument("--lang", choices=["he", "en"], default="he", help="Summary language")
    p.add_argument("--model", default="gpt-3.5-turbo", help="LLM model name")
    p.add_argument("--redact", action="store_true", help="Redact common PII before sending to the LLM")
    p.add_argument("--section-style", choices=["brief", "detailed"], default="brief", help="Summary format style")
    p.add_argument("--max-chars", type=int, default=2000, help="Approx chunk size in characters")
    p.add_argument("--temperature", type=float, default=0.2, help="LLM temperature")
    args = p.parse_args()

    return Config(
        input_pdf=Path(args.input).expanduser(),
        output_md=Path(args.output).expanduser(),
        lang=args.lang,
        model=args.model,
        redact=args.redact,
        section_style=args.section_style,
        max_chars_per_chunk=args.max_chars,
        temperature=args.temperature,
    )


def main():
    cfg = parse_args()
    final_md, metrics = run(cfg)
    print("\n✅ Done! Summary written to:", cfg.output_md)
    print("📊 Metrics:", metrics)


if __name__ == "__main__":
    main()
