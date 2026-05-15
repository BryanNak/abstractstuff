#!/usr/bin/env python3
"""Extract abstracts from research-paper PDFs using a local LLM.

Flow:
  1. PyMuPDF reads the first 2 pages of the PDF as plain text.
  2. We POST that text + a prompt to a locally running OpenAI-compatible
     LLM server (e.g. mlx-omni-server / omlx on Apple Silicon, llama.cpp
     server, vLLM, LM Studio).
  3. The model returns a JSON object containing the abstract verbatim;
     we write it to disk as a per-paper text file.

Recommended setup (Apple Silicon, used to develop and test this script):

    # 1. Pull a small MLX instruct model (~4 GB). Qwen3-4B-Instruct at
    #    8-bit follows the extraction prompt reliably and runs fast on M-series.
    huggingface-cli download lmstudio-community/Qwen3-4B-Instruct-2507-MLX-8bit \\
        --local-dir ~/models/Qwen3-4B-Instruct-2507-MLX-8bit

    # 2. Start mlx-omni-server (omlx) pointing at that model. It will
    #    listen on http://localhost:8000 by default and exposes an
    #    OpenAI-compatible /v1/chat/completions endpoint.

    # 3. If your server requires auth, export an API key:
    export LLM_API_KEY=your-key-here

Then:
    python extract_abstract.py papers/
    python extract_abstract.py papers/ -o ~/Desktop/my_abstracts
    python extract_abstract.py paper.pdf --json

Other OpenAI-compatible servers (llama.cpp server, vLLM, LM Studio, etc.)
work the same way — point --llm-url at the server.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

try:
    import fitz  # PyMuPDF
except ImportError:
    sys.stderr.write("Missing dependency: pymupdf. Install with `pip install pymupdf`.\n")
    sys.exit(1)

try:
    import requests
except ImportError:
    sys.stderr.write("Missing dependency: requests. Install with `pip install requests`.\n")
    sys.exit(1)


DEFAULT_LLM_URL = "http://localhost:8000"


# ---------- PDF text extraction ----------

def extract_pdf_text(pdf_path: Path, max_pages: int = 2) -> str:
    """Read the first `max_pages` pages as plain text. Column ordering doesn't
    need to be perfect — the LLM can reassemble across columns."""
    chunks: list[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc[:max_pages]:
            t = page.get_text("text") or ""
            chunks.append(t)
    return "\n\n".join(chunks).strip()


def extract_title(pdf_path: Path) -> Optional[str]:
    """Best-effort paper title (metadata first, then largest font on page 1)."""
    try:
        with fitz.open(pdf_path) as doc:
            meta_title = (doc.metadata or {}).get("title", "") or ""
            meta_title = meta_title.strip()
            if (
                meta_title
                and meta_title.lower() not in {"untitled", "title", "n/a"}
                and not meta_title.lower().endswith((".pdf", ".dvi"))
                and len(meta_title) >= 8
            ):
                return meta_title

            if len(doc) == 0:
                return None
            page = doc[0]
            data = page.get_text("dict")
            cands: list[tuple[float, float, str]] = []
            for block in data.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    text = " ".join(s.get("text", "") for s in spans).strip()
                    if len(text) < 4:
                        continue
                    max_size = max(s.get("size", 0) for s in spans)
                    y_top = line.get("bbox", [0, 0, 0, 0])[1]
                    cands.append((max_size, y_top, text))
            if not cands:
                return None
            top_size = max(c[0] for c in cands)
            page_height = page.rect.height
            lines = [(y, t) for sz, y, t in cands
                     if abs(sz - top_size) < 0.5 and y < page_height * 0.5]
            lines.sort(key=lambda c: c[0])
            title = re.sub(r"\s+", " ", " ".join(t for _, t in lines)).strip()
            return title or None
    except Exception:
        return None


# ---------- LLM client (llama.cpp server, OpenAI-compatible API) ----------

class LLMError(Exception):
    pass


SYSTEM_PROMPT = """\
You extract the abstract from the opening pages of a research paper.

OUTPUT FORMAT (REQUIRED): a single JSON object with one key, "abstract".
- If the abstract is present, set "abstract" to the verbatim text of the
  abstract (exact wording, exact sentence order). Newlines inside the
  abstract should be replaced with single spaces.
- If there is no abstract in the input, set "abstract" to null.
- Output the JSON object and nothing else. No prose before or after, no
  markdown fences.

What counts as the abstract:
- One or more paragraphs near the top of the paper that summarize the
  research question, methods, and findings.
- It may or may not be labeled with the word "Abstract". It typically sits
  between the author/affiliation block and the body of the paper.
- Structured abstracts use sub-headers like Background, Methods, Results,
  Conclusions — include ALL of those sub-sections; they are part of the
  abstract.

What is NOT part of the abstract (exclude these even if they sit next to it):
- Title, authors, affiliations, dates, journal info, page headers/footers.
- JEL classification codes, keyword lists, acknowledgements.
- Footnotes or asterisk-marked author notes (e.g. "* We thank ...").
- Any introduction text, even if it follows immediately with no header
  break.

How to find an UNLABELED abstract:
- It is the SHORT paragraph (usually 3-8 sentences, ~80-250 words) that
  sits between the author/affiliation line and the start of the main body.
- It is often immediately followed by JEL codes, keywords, or by the
  first body paragraph (which typically begins with a section heading
  like "1. Introduction", a roman numeral, or a drop-cap letter that
  appears in the extracted text as a single capital letter on its own
  line, e.g. "M\nore than ...").
- The introduction that follows the abstract is usually LONGER and more
  detailed, and may even start with nearly the same wording as the
  abstract. If you see two candidate passages where one is short and the
  other is long, the SHORT one is the abstract; the long one is the
  introduction. Never include both.

Example 1 (labeled abstract)
=============================
INPUT:
The Effects of Minimum Wage on Teen Employment

Jane Smith                    John Doe
University of A               University of B
March 2024

Abstract
We use county-level variation in minimum wage increases between 2010 and
2020 to estimate effects on teen employment. Using a difference-in-
differences design, we find a 2.3% reduction in teen employment per 10%
wage increase, concentrated in the fast-food sector. Results are robust
to alternative control groups.

JEL: J38, J23
Keywords: minimum wage, teen employment

1. Introduction
The debate over minimum wage policy has a long history in labor economics.
Card and Krueger (1994) famously challenged the consensus ...

OUTPUT:
{"abstract": "We use county-level variation in minimum wage increases between 2010 and 2020 to estimate effects on teen employment. Using a difference-in-differences design, we find a 2.3% reduction in teen employment per 10% wage increase, concentrated in the fast-food sector. Results are robust to alternative control groups."}

Example 2 (UNLABELED abstract, AEA economics-journal style)
============================================================
INPUT:
American Economic Journal: Applied 2023, 15(2): 1-30

Roads, Trade, and Rural Employment in Kenya

By Alice Doe and Bob Roe*

Rural road investment in Kenya doubled between 2008 and 2018.
We exploit staggered upgrades of feeder roads to estimate effects
on non-farm employment. Households within 5 km of an upgraded
road increase off-farm hours by 22 percent and switch toward
trade and services. Effects are larger for women than for men.
(JEL O18, R42, J21)

* Doe: Stanford (email: alice@stanford.edu); Roe: MIT (email: bob@mit.edu).
We thank seminar participants ...

R
ural infrastructure has long been thought to be a key driver of
structural transformation. Between 2008 and 2018, the Kenyan
government invested over $4 billion in feeder roads, more than
doubling the rural network. In this paper we use the staggered ...

OUTPUT:
{"abstract": "Rural road investment in Kenya doubled between 2008 and 2018. We exploit staggered upgrades of feeder roads to estimate effects on non-farm employment. Households within 5 km of an upgraded road increase off-farm hours by 22 percent and switch toward trade and services. Effects are larger for women than for men."}

Notice in Example 2: there is no "Abstract" header. The abstract is the
SHORT italic-style paragraph between "By Alice Doe and Bob Roe*" and the
JEL codes. The paragraph that follows the drop-cap "R" ("Rural
infrastructure has long been thought ...") is the INTRODUCTION and must
not be included, even though it talks about the same topic.
"""


def llm_is_alive(url: str, timeout: float = 3.0) -> bool:
    try:
        r = requests.get(f"{url.rstrip('/')}/health", timeout=timeout)
        if r.ok:
            return True
    except requests.RequestException:
        pass
    # Fallback: try the OpenAI-compatible models endpoint.
    try:
        r = requests.get(f"{url.rstrip('/')}/v1/models", timeout=timeout)
        return r.ok
    except requests.RequestException:
        return False


def _parse_llm_json(content: str) -> Optional[str]:
    """Pull the "abstract" field out of the model's JSON reply.

    Returns the abstract string, or None if the model reported no abstract.
    Raises LLMError if the reply isn't usable JSON or is missing the key.
    """
    content = (content or "").strip()
    # Strip a ```json ... ``` fence if the model added one despite instructions.
    fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", content)
    if fenced:
        content = fenced.group(1).strip()
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        # Last resort: grab the first balanced-looking {...} block.
        m = re.search(r"\{[\s\S]*\}", content)
        if not m:
            raise LLMError(f"LLM did not return JSON: {content[:200]}")
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise LLMError(f"LLM returned malformed JSON: {e}; body: {content[:200]}")
    if not isinstance(obj, dict) or "abstract" not in obj:
        raise LLMError(f"LLM JSON missing 'abstract' key: {content[:200]}")
    val = obj["abstract"]
    if val is None:
        return None
    if not isinstance(val, str):
        raise LLMError(f"LLM 'abstract' was not a string: {type(val).__name__}")
    val = val.strip()
    return val or None


def call_llm(page_text: str, url: str, api_key: Optional[str] = None,
             timeout: float = 180.0) -> Optional[str]:
    """Ask the local LLM to extract the abstract from `page_text`.

    Returns the abstract string, or None if the model reports no abstract.
    """
    endpoint = f"{url.rstrip('/')}/v1/chat/completions"
    payload = {
        # llama-server / mlx-omni-server ignore the model name and use whatever
        # is loaded; we set it for OpenAI-API conformance.
        "model": "Qwen3-4B-Instruct-2507-MLX-8bit",
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "max_tokens": 5000,
        # JSON mode: most OpenAI-compatible servers honor this; ones that
        # don't will ignore the field, and _parse_llm_json still recovers.
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"INPUT:\n{page_text}\n\nReturn the JSON object now."},
        ],
    }
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        r = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        raise LLMError(f"HTTP error: {e}")
    if not r.ok:
        raise LLMError(f"LLM HTTP {r.status_code}: {r.text[:300]}")
    try:
        data = r.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError) as e:
        raise LLMError(f"Unexpected response shape: {e}; body: {r.text[:300]}")
    return _parse_llm_json(content)


# ---------- top-level extraction ----------

@dataclass
class Result:
    pdf: str
    abstract: Optional[str]
    title: Optional[str] = None
    error: Optional[str] = None
    elapsed_s: Optional[float] = None


def extract_abstract(pdf_path: Path, llm_url: str,
                     api_key: Optional[str] = None) -> Result:
    t0 = time.time()
    title = extract_title(pdf_path)
    try:
        page_text = extract_pdf_text(pdf_path)
    except Exception as e:
        return Result(str(pdf_path), None, title=title,
                      error=f"PDF read error: {e}",
                      elapsed_s=round(time.time() - t0, 2))
    if not page_text:
        return Result(str(pdf_path), None, title=title,
                      error="no extractable text (scanned PDF? try OCR with ocrmypdf)",
                      elapsed_s=round(time.time() - t0, 2))

    try:
        answer = call_llm(page_text, llm_url, api_key=api_key)
    except LLMError as e:
        return Result(str(pdf_path), None, title=title, error=str(e),
                      elapsed_s=round(time.time() - t0, 2))

    elapsed = round(time.time() - t0, 2)
    if answer is None:
        return Result(str(pdf_path), None, title=title,
                      error="LLM reported no abstract in the first pages",
                      elapsed_s=elapsed)

    answer = re.sub(r"[ \t]+\n", "\n", answer).strip()
    return Result(str(pdf_path), answer, title=title, elapsed_s=elapsed)


# ---------- filesystem helpers ----------

def gather_pdfs(inputs: list[Path]) -> list[Path]:
    pdfs: list[Path] = []
    for p in inputs:
        if p.is_dir():
            pdfs.extend(sorted(p.glob("*.pdf")))
        elif p.suffix.lower() == ".pdf" and p.exists():
            pdfs.append(p)
        else:
            sys.stderr.write(f"skipping {p}: not a PDF or directory\n")
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in pdfs:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


_BAD_FN_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def sanitize_filename(name: str, max_len: int = 150) -> str:
    name = _BAD_FN_CHARS.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if len(name) > max_len:
        name = name[:max_len].rstrip(" .")
    return name or "untitled"


def write_abstract_file(res: Result, out_dir: Path) -> Optional[Path]:
    if not res.abstract:
        return None
    base = res.title or Path(res.pdf).stem
    out_path = out_dir / f"{sanitize_filename(base)}_abstract.txt"
    if out_path.exists():
        i = 2
        while True:
            cand = out_dir / f"{sanitize_filename(base)}_abstract_{i}.txt"
            if not cand.exists():
                out_path = cand
                break
            i += 1
    out_path.write_text(res.abstract + "\n", encoding="utf-8")
    return out_path


# ---------- CLI ----------

LLM_SETUP_HINT = """\
Local LLM server is not reachable at {url}.

Start an OpenAI-compatible LLM server (e.g. mlx-omni-server, llama.cpp
server, vLLM, LM Studio) and leave it running. On Apple Silicon, a known-
good combination is:

    huggingface-cli download lmstudio-community/Qwen3-4B-Instruct-2507-MLX-8bit \\
        --local-dir ~/models/Qwen3-4B-Instruct-2507-MLX-8bit

    # then start mlx-omni-server pointing at that model (default port 8000)

Then re-run this script. Use --llm-url if your server is on a different
host or port, and --api-key (or env var LLM_API_KEY) if it requires auth.
"""


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Extract abstracts from research-paper PDFs using a local LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python extract_abstract.py paper.pdf\n"
               "  python extract_abstract.py papers/\n"
               "  python extract_abstract.py papers/ -o ~/Desktop/abstracts\n"
               "  python extract_abstract.py papers/ --json > out.jsonl",
    )
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="PDF file(s) and/or directories of PDFs.")
    ap.add_argument("-o", "--output-dir", type=Path, default=Path("abstracts"),
                    help="Where to write per-paper abstract files (default: ./abstracts).")
    ap.add_argument("--llm-url", default=DEFAULT_LLM_URL,
                    help=f"Local LLM server URL (default: {DEFAULT_LLM_URL}).")
    ap.add_argument("--api-key", default=None,
                    help="Bearer token for the LLM server. "
                         "Falls back to env var LLM_API_KEY or OPENAI_API_KEY.")
    ap.add_argument("--no-write", action="store_true",
                    help="Don't write output files, just print to stdout.")
    ap.add_argument("--json", action="store_true",
                    help="Emit JSON Lines output to stdout.")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")

    if not llm_is_alive(args.llm_url):
        sys.stderr.write(LLM_SETUP_HINT.format(url=args.llm_url))
        return 2

    pdfs = gather_pdfs(args.inputs)
    if not pdfs:
        sys.stderr.write("No PDFs to process.\n")
        return 1

    out_dir = args.output_dir
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_failed = 0
    for pdf in pdfs:
        res = extract_abstract(pdf, args.llm_url, api_key=api_key)
        written: Optional[Path] = None
        if res.abstract and not args.no_write:
            written = write_abstract_file(res, out_dir)
            if written:
                n_written += 1
        if not res.abstract:
            n_failed += 1

        if args.json:
            payload = asdict(res)
            if written:
                payload["output_file"] = str(written)
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(f"=== {pdf} ===")
            if res.title:
                print(f"title: {res.title}")
            if res.abstract:
                print(f"[LLM, {res.elapsed_s}s]")
                if written:
                    print(f"-> wrote {written}")
                print()
                print(res.abstract)
            else:
                print(f"[no abstract: {res.error}]")
            print()

    if not args.json:
        sys.stderr.write(
            f"\nDone. {n_written} written to {out_dir}/, "
            f"{n_failed} failed, {len(pdfs)} total.\n"
        )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
