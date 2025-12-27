# Agentic RAG Setup Guide

> **Purpose:** Step-by-step guide for building an agentic RAG system that accurately chunks documents, preserves TRUE page numbers for citation, and enables intelligent retrieval with full traceability.

---

## Architecture Overview

| Component | Technology |
|-----------|------------|
| **Storage** | CSV files (chunks with metadata) |
| **Search** | 3 paths: Keywords, OpenAI, or Ollama |
| **Chunking** | Claude-powered semantic chunking |
| **Citations** | TRUE page + paragraph locator |

---

## Table of Contents

1. [Part 1: System Setup](#part-1-system-setup)
2. [Part 2: PDF Ingestion](#part-2-pdf-ingestion)
3. [Part 3: PDF to Markdown Conversion](#part-3-pdf-to-markdown-conversion)
4. [Part 4: Document Classification](#part-4-document-classification)
5. [Part 5: Semantic Chunking](#part-5-semantic-chunking-claude-powered)
6. [Part 6: Chunk Verification](#part-6-chunk-verification)
7. [Part 7: Choose Your Search Path](#part-7-choose-your-search-path)
8. [Path A: CSV Keyword Search](#path-a-csv-keyword-search-default)
9. [Path B: OpenAI Embeddings](#path-b-openai-embeddings)
10. [Path C: Ollama Local Embeddings](#path-c-ollama-local-embeddings)
11. [Part 8: Agentic Search & Synthesis](#part-8-agentic-search--synthesis)
12. [Script Templates](#script-templates)

---

## Part 1: System Setup

### 1.1 Prerequisites

- Python 3.10 or higher
- Node.js 18+ (for Claude CLI)
- Git (for version control)
- 8GB+ RAM recommended for large documents

### 1.2 Install Python Packages

```bash
pip install pypdf anthropic pandas python-dotenv
```

### 1.3 Install Claude CLI

```bash
npm install -g @anthropic-ai/claude-code
claude login
```

Verify installation:
```bash
claude --version
```

### 1.4 Create Directory Structure

```bash
mkdir -p project_folder/{references/{pdf,md},research/{chunk_checkpoints,keyword_checkpoints},scripts}
```

**Final structure:**
```
project_folder/
├── references/
│   ├── pdf/                    # User places PDFs here
│   └── md/                     # Extracted markdown
├── research/
│   ├── source_index.md         # Document metadata
│   ├── chunks.csv              # Basic chunks (optional)
│   ├── chunks_v2.csv           # Smart chunks
│   ├── chunks_v2_keywords.csv  # With keywords (Path A)
│   ├── chunk_checkpoints/      # Resume files
│   └── keyword_checkpoints/    # Keyword resume
├── scripts/
│   ├── extract_pdfs.py
│   ├── smart_chunk_claude.py
│   ├── add_keywords.py
│   ├── search_chunks.py
│   └── agentic_query.py
└── CLAUDE.md
```

---

## Part 2: PDF Ingestion

### 2.1 Place PDFs

Copy all PDF files to `references/pdf/`

**Naming convention:** `Author_Year_Title.pdf`

Examples:
- `Smith_2023_Machine_Learning.pdf`
- `Brown_2022_Neural_Networks.pdf`
- `Chen_2021_Deep_Learning_Survey.pdf`

### 2.2 Create Source Index

Create `research/source_index.md`:

```markdown
# Source Index

| Filename | Type | Pages | Page Offset | Notes |
|----------|------|-------|-------------|-------|
| Smith_2023_Machine_Learning.pdf | Journal Article | 20 | +271 | PDF p1 = p272 |
| Brown_2022_Neural_Networks.pdf | Book Chapter | 45 | 0 | No offset |
| Chen_2021_Deep_Learning_Survey.pdf | Survey Paper | 35 | +99 | PDF p1 = p100 |
```

**Page Offset Explained:**
- **TRUE page** = printed page number visible in document header/footer
- **PDF page** = page number shown in PDF viewer
- **Offset** = TRUE page - PDF page

---

## Part 3: PDF to Markdown Conversion

### 3.1 Extraction Script

Create `scripts/extract_pdfs.py`:

```python
#!/usr/bin/env python3
"""
Extract PDFs to markdown with page markers.
Output: references/md/Filename.md
"""

import pypdf
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# ============ CONFIGURE THESE PATHS ============
PROJECT_DIR = Path(".")  # Update to your project path
PDF_DIR = PROJECT_DIR / "references" / "pdf"
MD_DIR = PROJECT_DIR / "references" / "md"
# ===============================================

MD_DIR.mkdir(parents=True, exist_ok=True)

progress_lock = threading.Lock()
progress = {"completed": 0, "total": 0}


def extract_pdf(pdf_path: Path) -> tuple[str, bool, str]:
    """Extract single PDF to markdown."""
    try:
        output_path = MD_DIR / f"{pdf_path.stem}.md"

        # Skip if already extracted
        if output_path.exists():
            with progress_lock:
                progress["completed"] += 1
                print(f"[{progress['completed']:02d}/{progress['total']}] SKIP: {pdf_path.name}")
            return (pdf_path.name, True, "Already exists")

        reader = pypdf.PdfReader(str(pdf_path))

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"# {pdf_path.stem}\n\n")

            for i, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                # Clean up common OCR artifacts
                text = text.replace("\x00", "")
                f.write(f"## Page {i}\n\n{text}\n\n")

        with progress_lock:
            progress["completed"] += 1
            print(f"[{progress['completed']:02d}/{progress['total']}] OK: {pdf_path.name} ({len(reader.pages)} pages)")

        return (pdf_path.name, True, f"{len(reader.pages)} pages")

    except Exception as e:
        with progress_lock:
            progress["completed"] += 1
            print(f"[{progress['completed']:02d}/{progress['total']}] ERROR: {pdf_path.name} - {str(e)[:50]}")
        return (pdf_path.name, False, str(e))


def main():
    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {PDF_DIR}")
        return

    progress["total"] = len(pdf_files)
    print(f"Extracting {len(pdf_files)} PDFs to markdown...")
    print(f"Output: {MD_DIR}")
    print("-" * 60)

    results = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(extract_pdf, f): f for f in pdf_files}
        for future in as_completed(futures):
            results.append(future.result())

    # Summary
    success = sum(1 for _, ok, _ in results if ok)
    print("-" * 60)
    print(f"COMPLETE: {success}/{len(pdf_files)} successful")


if __name__ == "__main__":
    main()
```

### 3.2 Run Extraction

```bash
cd project_folder
python scripts/extract_pdfs.py
```

### 3.3 Output

- Creates `references/md/Filename.md` for each PDF
- Each page marked with `## Page N`

---

## Part 4: Document Classification

### 4.1 Document Types

| Type | Key Markers |
|------|-------------|
| **Journal Article** | DOI, abstract, methodology section, journal name |
| **Book Chapter** | Part of larger work, chapter numbers |
| **Technical Report** | Organization header, report number |
| **White Paper** | Executive summary, no peer review |
| **Dissertation** | University, committee, chapters |

### 4.2 Page Offset Detection

1. Open the PDF in a viewer
2. Look at **printed page number** in header/footer (TRUE page)
3. Note **PDF viewer page number**
4. Calculate: `Offset = TRUE page - PDF page`

**Common patterns:**
| Document Type | Typical Offset |
|---------------|----------------|
| Journal article (pages 272-300) | +271 (PDF p1 = p272) |
| Book chapter (starts page 45) | +44 (PDF p1 = p45) |
| Standalone document | 0 (no offset) |

### 4.3 Update Source Index

After classifying each document, update `research/source_index.md` with:
- Document type
- Page offset
- Any special notes (OCR quality, missing pages, etc.)

---

## Part 5: Semantic Chunking (Claude-Powered)

### 5.1 Why Smart Chunking?

| Basic Chunking | Smart Chunking |
|----------------|----------------|
| Splits at fixed char count | Splits at topic boundaries |
| Breaks mid-sentence | Preserves complete thoughts |
| No OCR cleanup | Removes artifacts |
| No TRUE page detection | Detects printed page numbers |

### 5.2 Smart Chunking Script

Create `scripts/smart_chunk_claude.py`:

```python
#!/usr/bin/env python3
"""
Smart Chunking using Claude CLI - AI-powered semantic chunking.

This script uses Claude to:
1. Keep topics together naturally
2. Detect true page numbers from context (headers/footers)
3. Remove OCR artifacts (random page numbers mid-sentence)
4. Preserve exact original text

Output: research/chunks_v2.csv
"""

import os
import sys
import subprocess
import json
import csv
import re
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import argparse

# ============ CONFIGURE THESE PATHS ============
PROJECT_DIR = Path(".")  # Update to your project path
MD_DIR = PROJECT_DIR / "references" / "md"
OUTPUT_DIR = PROJECT_DIR / "research"
CHECKPOINT_DIR = OUTPUT_DIR / "chunk_checkpoints"
# ===============================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Config
MAX_CHARS_PER_SEGMENT = 80000  # ~20K tokens, safe for Haiku context
OVERLAP_CHARS = 2000  # Context overlap between segments
MAX_WORKERS = 5

# Thread-safe progress
progress_lock = threading.Lock()
progress = {"completed": 0, "total": 0, "errors": [], "chunks": 0}

CHUNK_PROMPT = '''You are a semantic text chunker for academic research papers. Your task is to create citation-ready chunks.

## YOUR TASKS

1. **IDENTIFY TRUE PAGE NUMBERS**
   - The "## Page N" markers are PDF page numbers
   - Look for PRINTED page numbers in headers/footers (first/last 3 lines of each page)
   - Common patterns: standalone "272", "Page 272", "| 272 |", "- 12 -"
   - If true page differs from PDF page, note the offset (e.g., PDF page 3 = true page 833)
   - For arXiv preprints: true_page usually equals pdf_page

2. **DETECT AND REMOVE OCR ARTIFACTS**
   - Random numbers mid-sentence are likely page numbers bleeding through
   - Example: "The authors 3 were researching" - that "3" is a page number artifact
   - Remove these artifacts but note which page they indicate
   - Rejoin hyphenated words: "emer-\\ngent" -> "emergent"

3. **CREATE SEMANTIC CHUNKS**
   - Keep related content together naturally
   - A definition and its explanation = one chunk
   - A research finding and its evidence = one chunk
   - A table and its caption = one chunk
   - Numbered/bulleted lists = one chunk
   - Split on section headings or topic changes

4. **PRESERVE EXACT TEXT**
   - Do NOT paraphrase or summarize
   - Copy the exact text (minus artifacts)
   - This is for citation verification

## CHUNK SIZE
- Target: 150-400 words
- Minimum: 50 words (merge tiny fragments)
- Maximum: 800 words (split at logical points if larger)

## OUTPUT FORMAT
Return ONLY a JSON array, no explanation:

[
  {{
    "chunk_text": "Exact text from source, artifacts removed, hyphenation fixed",
    "pdf_pages": [3],
    "true_page_start": 833,
    "true_page_end": 833
  }},
  {{
    "chunk_text": "Another chunk that spans pages...",
    "pdf_pages": [4, 5],
    "true_page_start": 834,
    "true_page_end": 835
  }}
]

## DOCUMENT TO CHUNK:

{content}

OUTPUT ONLY THE JSON ARRAY:'''


def call_claude_cli(prompt: str, timeout: int = 300) -> str:
    """Call Claude CLI with prompt via stdin."""
    try:
        claude_cmd = shutil.which("claude") or "claude"
        result = subprocess.run(
            [claude_cmd, "-p", "--output-format", "text", "--model", "haiku"],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}
        )
        return result.stdout.strip() if result.returncode == 0 else f"Error: {result.stderr}"
    except subprocess.TimeoutExpired:
        return "Error: Claude CLI timeout"
    except Exception as e:
        return f"Error: {str(e)}"


def extract_author_year(filename: str) -> str:
    """Extract author and year from filename."""
    match = re.match(r'^([A-Za-z]+).*?(\d{4})', filename)
    if match:
        return f"{match.group(1)} {match.group(2)}"
    match = re.match(r'^([A-Za-z]+)_(\d{4})', filename)
    if match:
        return f"{match.group(1)} {match.group(2)}"
    return filename[:30]


def split_into_segments(content: str) -> list[tuple[str, int, int]]:
    """Split large content into overlapping segments by page markers."""
    page_pattern = re.compile(r'^## (?:\[)?Page (\d+)(?:\])?', re.MULTILINE)
    pages = list(page_pattern.finditer(content))

    if not pages:
        return [(content, 1, 1)]

    if len(content) <= MAX_CHARS_PER_SEGMENT:
        first_page = int(pages[0].group(1))
        last_page = int(pages[-1].group(1))
        return [(content, first_page, last_page)]

    segments = []
    current_start = 0
    current_start_page = int(pages[0].group(1))

    for i, page_match in enumerate(pages):
        page_num = int(page_match.group(1))
        page_pos = page_match.start()
        segment_size = page_pos - current_start

        if segment_size > MAX_CHARS_PER_SEGMENT and i > 0:
            prev_match = pages[i - 1]
            end_page = int(prev_match.group(1))
            segment_content = content[current_start:page_pos]
            segments.append((segment_content, current_start_page, end_page))
            overlap_start = prev_match.start()
            current_start = overlap_start
            current_start_page = end_page

    if current_start < len(content):
        last_page = int(pages[-1].group(1))
        segment_content = content[current_start:]
        segments.append((segment_content, current_start_page, last_page))

    return segments


def parse_claude_response(response: str) -> list[dict]:
    """Parse JSON response from Claude."""
    response = response.strip()
    if response.startswith("```"):
        end_marker = response.rfind("```")
        if end_marker > 3:
            response = response[response.find("\n")+1:end_marker]

    start = response.find("[")
    end = response.rfind("]") + 1
    if start == -1 or end == 0:
        return []

    try:
        chunks = json.loads(response[start:end])
        return chunks if isinstance(chunks, list) else []
    except json.JSONDecodeError:
        try:
            last_brace = response[start:].rfind("}")
            if last_brace > 0:
                fixed = response[start:start+last_brace+1] + "]"
                return json.loads(fixed)
        except:
            pass
    return []


def generate_chunk_id(author_year: str, true_page: int, chunk_num: int) -> str:
    """Generate unique chunk ID."""
    clean = author_year.lower().replace(" ", "_").replace(",", "").replace(".", "")
    return f"{clean}_p{true_page}_c{chunk_num}"


def process_file(md_path: Path) -> list[dict]:
    """Process a single markdown file and return chunks."""
    name = md_path.stem
    checkpoint_path = CHECKPOINT_DIR / f"{name}.json"

    # Check for existing checkpoint (enables resume)
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            with progress_lock:
                progress["completed"] += 1
                progress["chunks"] += len(cached)
                print(f"[{progress['completed']:02d}/{progress['total']}] CACHED: {name[:50]} ({len(cached)} chunks)")
            return cached
        except:
            pass

    try:
        content = md_path.read_text(encoding="utf-8", errors="replace")
        author_year = extract_author_year(md_path.name)
        segments = split_into_segments(content)
        all_chunks = []
        chunk_counter = {}

        for seg_idx, (segment, start_page, end_page) in enumerate(segments):
            if len(segments) > 1:
                print(f"    Segment {seg_idx + 1}/{len(segments)} (pages {start_page}-{end_page})")

            prompt = CHUNK_PROMPT.format(content=segment)
            response = call_claude_cli(prompt, timeout=300)

            if response.startswith("Error:"):
                print(f"    Error in segment {seg_idx + 1}: {response[:100]}")
                continue

            raw_chunks = parse_claude_response(response)
            for chunk in raw_chunks:
                if not chunk.get("chunk_text"):
                    continue

                pdf_pages = chunk.get("pdf_pages", [1])
                true_start = chunk.get("true_page_start", pdf_pages[0] if pdf_pages else 1)
                true_end = chunk.get("true_page_end", true_start)

                if true_start not in chunk_counter:
                    chunk_counter[true_start] = 0
                chunk_counter[true_start] += 1
                chunk_id = generate_chunk_id(author_year, true_start, chunk_counter[true_start])

                pdf_page_str = "-".join(map(str, pdf_pages)) if len(pdf_pages) > 1 else str(pdf_pages[0]) if pdf_pages else "1"
                true_page_str = f"{true_start}-{true_end}" if true_end != true_start else str(true_start)

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "source_file": md_path.name,
                    "author_year": author_year,
                    "pdf_page": pdf_page_str,
                    "true_page": true_page_str,
                    "chunk_text": chunk["chunk_text"]
                })

        # Save checkpoint
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, indent=2, ensure_ascii=False)

        with progress_lock:
            progress["completed"] += 1
            progress["chunks"] += len(all_chunks)
            print(f"[{progress['completed']:02d}/{progress['total']}] OK: {name[:50]} ({len(all_chunks)} chunks)")

        return all_chunks

    except Exception as e:
        with progress_lock:
            progress["completed"] += 1
            progress["errors"].append((name, str(e)))
            print(f"[{progress['completed']:02d}/{progress['total']}] ERROR: {name[:50]} - {str(e)[:50]}")
        return []


def main():
    parser = argparse.ArgumentParser(description="Smart chunking using Claude CLI")
    parser.add_argument("--file", help="Process only files matching this pattern")
    parser.add_argument("--sample", type=int, help="Process only first N files")
    parser.add_argument("--output", default="chunks_v2.csv", help="Output CSV filename")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Parallel workers")
    args = parser.parse_args()

    md_files = list(MD_DIR.glob(args.file or "*.md"))
    if args.sample:
        md_files = md_files[:args.sample]

    if not md_files:
        print("No markdown files found!")
        return

    progress["total"] = len(md_files)
    print(f"Smart Chunking {len(md_files)} files with {args.workers} parallel workers...")
    print(f"Output: {OUTPUT_DIR / args.output}")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("-" * 60)

    all_chunks = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_file, f): f for f in md_files}
        for future in as_completed(futures):
            all_chunks.extend(future.result())

    all_chunks.sort(key=lambda x: (x["source_file"], x["chunk_id"]))

    output_path = OUTPUT_DIR / args.output
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        if all_chunks:
            writer = csv.DictWriter(f, fieldnames=all_chunks[0].keys())
            writer.writeheader()
            writer.writerows(all_chunks)

    print("-" * 60)
    print(f"COMPLETE: {progress['completed']} files, {len(all_chunks)} chunks")
    print(f"Output: {output_path}")
    if progress["errors"]:
        print(f"Errors: {len(progress['errors'])}")


if __name__ == "__main__":
    main()
```

### 5.3 Run Smart Chunking

```bash
# Full run (all files, 5 parallel workers)
python scripts/smart_chunk_claude.py --workers 5

# Test with sample files
python scripts/smart_chunk_claude.py --sample 3 --workers 3

# Resume interrupted run (automatic - reads checkpoints)
python scripts/smart_chunk_claude.py --workers 5

# Process specific file pattern
python scripts/smart_chunk_claude.py --file "Smith*.md" --workers 3
```

### 5.4 Output

`research/chunks_v2.csv` with columns:
- `chunk_id` - Unique identifier (e.g., `smith_2023_p45_c1`)
- `source_file` - Original filename
- `author_year` - Extracted author and year
- `pdf_page` - PDF viewer page number
- `true_page` - Printed page number (for citations)
- `chunk_text` - Verbatim chunk text

---

## Part 6: Chunk Verification

### 6.1 Quality Metrics

| Metric | Target |
|--------|--------|
| Chunks per source | 50-500 (varies by document length) |
| Avg chunk size | 150-400 words |
| Sources with 0 chunks | 0 (re-extract if any fail) |

### 6.2 Spot Check Process

1. **Sample 5-10 chunks** from different sources
2. **Open original PDF**
3. **Verify TRUE page** matches printed page number
4. **Verify chunk text** matches source exactly

### 6.3 Common Issues

| Issue | Fix |
|-------|-----|
| TRUE page = PDF page (should differ) | Update source_index.md with correct offset |
| 0 chunks from source | Re-extract PDF, check for encoding issues |
| Garbled text | OCR quality issue, may need better PDF source |
| Missing pages | Check if PDF is complete |

---

## Part 7: Choose Your Search Path

> **DECISION POINT:** After chunking is complete, choose your search/retrieval method.

### Options

| Path | Method | Cost | Setup | Best For |
|------|--------|------|-------|----------|
| **A** | CSV Keyword Search | Free | Low | Citation work, small corpora |
| **B** | OpenAI Embeddings | ~$0.02/1M tokens | Medium | Semantic search, large corpora |
| **C** | Ollama Local | Free | High | Offline, privacy-sensitive |

**Choose:**
- **Path A** if you want simplicity and citation accuracy
- **Path B** if you want semantic similarity and have OpenAI API access
- **Path C** if you need offline/local operation

---

## Path A: CSV Keyword Search (Default)

### A.1 Keyword Enhancement

#### A.1.1 Why Keywords?

- Enable term-based search
- Find specific quotes by concept
- Build citation verification database

#### A.1.2 Keyword Script

Create `scripts/add_keywords.py`:

```python
#!/usr/bin/env python3
"""
Add searchable keywords to chunks using Claude.

Input: research/chunks_v2.csv
Output: research/chunks_v2_keywords.csv
"""

import os
import subprocess
import json
import csv
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import argparse

# ============ CONFIGURE THESE PATHS ============
PROJECT_DIR = Path(".")
INPUT_CSV = PROJECT_DIR / "research" / "chunks_v2.csv"
OUTPUT_CSV = PROJECT_DIR / "research" / "chunks_v2_keywords.csv"
CHECKPOINT_DIR = PROJECT_DIR / "research" / "keyword_checkpoints"
# ===============================================

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 25
MAX_WORKERS = 5

progress_lock = threading.Lock()
progress = {"completed": 0, "total": 0}

KEYWORD_PROMPT = '''Extract 3-5 searchable key terms from each chunk. Focus on:
- Technical concepts and terminology
- Named entities (people, organizations, methods)
- Domain-specific jargon

Return JSON array with chunk_id and key_terms:

{chunks}

OUTPUT FORMAT (JSON only):
[
  {{"chunk_id": "smith_2023_p45_c1", "key_terms": ["machine learning", "neural network", "classification"]}},
  ...
]'''


def call_claude_cli(prompt: str, timeout: int = 120) -> str:
    """Call Claude CLI with prompt via stdin."""
    try:
        claude_cmd = shutil.which("claude") or "claude"
        result = subprocess.run(
            [claude_cmd, "-p", "--output-format", "text", "--model", "haiku"],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout
        )
        return result.stdout.strip() if result.returncode == 0 else f"Error: {result.stderr}"
    except Exception as e:
        return f"Error: {str(e)}"


def process_batch(batch: list[dict], batch_id: int) -> list[dict]:
    """Process a batch of chunks to extract keywords."""
    checkpoint_path = CHECKPOINT_DIR / f"batch_{batch_id:04d}.json"

    # Check checkpoint
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            pass

    # Format chunks for prompt
    chunks_text = json.dumps([
        {"chunk_id": c["chunk_id"], "text": c["chunk_text"][:500]}
        for c in batch
    ], indent=2)

    prompt = KEYWORD_PROMPT.format(chunks=chunks_text)
    response = call_claude_cli(prompt)

    # Parse response
    keywords_map = {}
    try:
        start = response.find("[")
        end = response.rfind("]") + 1
        if start >= 0 and end > start:
            parsed = json.loads(response[start:end])
            for item in parsed:
                keywords_map[item["chunk_id"]] = item.get("key_terms", [])
    except:
        pass

    # Merge keywords into chunks
    result = []
    for chunk in batch:
        chunk_copy = chunk.copy()
        terms = keywords_map.get(chunk["chunk_id"], [])
        chunk_copy["key_terms"] = ", ".join(terms) if terms else ""
        result.append(chunk_copy)

    # Save checkpoint
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    with progress_lock:
        progress["completed"] += 1
        print(f"[{progress['completed']:03d}/{progress['total']}] Batch {batch_id}")

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--sample", type=int, help="Process only first N chunks")
    args = parser.parse_args()

    # Load chunks
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        chunks = list(reader)

    if args.sample:
        chunks = chunks[:args.sample]

    # Create batches
    batches = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batches.append((chunks[i:i+BATCH_SIZE], i // BATCH_SIZE))

    progress["total"] = len(batches)
    print(f"Processing {len(chunks)} chunks in {len(batches)} batches...")

    all_results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_batch, b, bid): bid for b, bid in batches}
        for future in as_completed(futures):
            all_results.extend(future.result())

    # Sort by original order
    all_results.sort(key=lambda x: x["chunk_id"])

    # Write output
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        if all_results:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)

    print(f"Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
```

#### A.1.3 Run Keyword Enhancement

```bash
python scripts/add_keywords.py --workers 5
```

### A.2 Search Validation

Create `scripts/validate_search.py`:

```python
#!/usr/bin/env python3
"""Validate keyword search quality."""

import csv
from pathlib import Path
from collections import Counter

CSV_PATH = Path("research/chunks_v2_keywords.csv")

def main():
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        chunks = list(csv.DictReader(f))

    # Metrics
    total = len(chunks)
    with_keywords = sum(1 for c in chunks if c.get("key_terms", "").strip())

    all_terms = []
    for c in chunks:
        terms = [t.strip() for t in c.get("key_terms", "").split(",") if t.strip()]
        all_terms.extend(terms)

    coverage = with_keywords / total * 100 if total else 0
    avg_terms = len(all_terms) / total if total else 0

    print(f"Total chunks: {total}")
    print(f"With keywords: {with_keywords} ({coverage:.1f}%)")
    print(f"Avg terms/chunk: {avg_terms:.1f}")
    print(f"Unique terms: {len(set(all_terms))}")

    # Top terms
    print("\nTop 10 terms:")
    for term, count in Counter(all_terms).most_common(10):
        print(f"  {term}: {count}")


if __name__ == "__main__":
    main()
```

### A.3 Retrieval Interface

Create `scripts/search_chunks.py`:

```python
#!/usr/bin/env python3
"""Search chunks by keyword matching."""

import csv
import re
from pathlib import Path

CSV_PATH = Path("research/chunks_v2_keywords.csv")


def search_chunks(query: str, top_k: int = 10) -> list[dict]:
    """Search chunks by keyword matching."""
    query_terms = set(re.findall(r'\w+', query.lower()))

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        chunks = list(csv.DictReader(f))

    scored = []
    for chunk in chunks:
        # Score based on term matches in keywords and text
        keywords = set(re.findall(r'\w+', chunk.get("key_terms", "").lower()))
        text = set(re.findall(r'\w+', chunk.get("chunk_text", "").lower()))

        keyword_matches = len(query_terms & keywords)
        text_matches = len(query_terms & text)

        score = keyword_matches * 2 + text_matches  # Keywords weighted higher

        if score > 0:
            scored.append((score, chunk))

    # Sort by score descending
    scored.sort(key=lambda x: -x[0])

    return [chunk for _, chunk in scored[:top_k]]


def main():
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Query: ")

    results = search_chunks(query)

    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"Found: {len(results)} results")
    print(f"{'='*60}\n")

    for i, r in enumerate(results, 1):
        print(f"[{i}] {r['author_year']}, p. {r['true_page']}")
        print(f"    {r['chunk_text'][:200]}...")
        print()


if __name__ == "__main__":
    main()
```

**Usage:**
```bash
python scripts/search_chunks.py "machine learning optimization"
```

---

## Path B: OpenAI Embeddings

### B.1 Additional Setup

```bash
pip install openai chromadb
```

Set API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

### B.2 Generate Embeddings

Create `scripts/generate_embeddings_openai.py`:

```python
#!/usr/bin/env python3
"""Generate embeddings using OpenAI and store in ChromaDB."""

import csv
import os
from pathlib import Path
from openai import OpenAI
import chromadb

PROJECT_DIR = Path(".")
INPUT_CSV = PROJECT_DIR / "research" / "chunks_v2.csv"
CHROMA_DIR = PROJECT_DIR / "research" / "chroma_db"

client = OpenAI()
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def main():
    # Load chunks
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        chunks = list(csv.DictReader(f))

    print(f"Generating embeddings for {len(chunks)} chunks...")

    # Create/get collection
    collection = chroma_client.get_or_create_collection(
        name="rag_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    # Process in batches
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]

        texts = [c["chunk_text"] for c in batch]
        ids = [c["chunk_id"] for c in batch]
        metadatas = [{
            "source_file": c["source_file"],
            "author_year": c["author_year"],
            "true_page": c["true_page"],
            "pdf_page": c["pdf_page"]
        } for c in batch]

        # Get embeddings from OpenAI
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        embeddings = [e.embedding for e in response.data]

        # Add to ChromaDB
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

        print(f"  Processed {min(i+batch_size, len(chunks))}/{len(chunks)}")

    print(f"Done! Collection has {collection.count()} chunks")


if __name__ == "__main__":
    main()
```

### B.3 Vector Search

Create `scripts/search_openai.py`:

```python
#!/usr/bin/env python3
"""Semantic search using OpenAI embeddings."""

from pathlib import Path
from openai import OpenAI
import chromadb

CHROMA_DIR = Path("research/chroma_db")

client = OpenAI()
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def search_semantic(query: str, top_k: int = 10) -> list[dict]:
    """Search chunks using semantic similarity."""
    collection = chroma_client.get_collection("rag_chunks")

    # Embed query
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query]
    )
    query_embedding = response.data[0].embedding

    # Search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    # Format results
    output = []
    for i in range(len(results["ids"][0])):
        output.append({
            "chunk_id": results["ids"][0][i],
            "score": 1 - results["distances"][0][i],  # Convert distance to similarity
            "chunk_text": results["documents"][0][i],
            **results["metadatas"][0][i]
        })

    return output


def main():
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Query: ")

    results = search_semantic(query)

    print(f"\nQuery: {query}\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] Score: {r['score']:.3f} | {r['author_year']}, p. {r['true_page']}")
        print(f"    {r['chunk_text'][:200]}...")
        print()


if __name__ == "__main__":
    main()
```

---

## Path C: Ollama Local Embeddings

### C.1 Install Ollama

**Windows:** https://ollama.ai/download/windows

**Mac:**
```bash
brew install ollama
```

**Linux:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### C.2 Pull Embedding Model

```bash
ollama serve  # Start in background
ollama pull nomic-embed-text
```

Alternative models:
- `mxbai-embed-large` (1024 dims, high quality)
- `all-minilm` (384 dims, fast)

### C.3 Additional Setup

```bash
pip install ollama chromadb
```

### C.4 Generate Embeddings

Create `scripts/generate_embeddings_ollama.py`:

```python
#!/usr/bin/env python3
"""Generate embeddings using Ollama and store in ChromaDB."""

import csv
from pathlib import Path
import ollama
import chromadb

PROJECT_DIR = Path(".")
INPUT_CSV = PROJECT_DIR / "research" / "chunks_v2.csv"
CHROMA_DIR = PROJECT_DIR / "research" / "chroma_db_local"

MODEL = "nomic-embed-text"

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def main():
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        chunks = list(csv.DictReader(f))

    print(f"Generating embeddings for {len(chunks)} chunks using {MODEL}...")

    collection = chroma_client.get_or_create_collection(
        name="rag_chunks_local",
        metadata={"hnsw:space": "cosine"}
    )

    for i, chunk in enumerate(chunks):
        # Get embedding from Ollama
        response = ollama.embeddings(model=MODEL, prompt=chunk["chunk_text"])
        embedding = response["embedding"]

        # Add to ChromaDB
        collection.add(
            ids=[chunk["chunk_id"]],
            embeddings=[embedding],
            documents=[chunk["chunk_text"]],
            metadatas=[{
                "source_file": chunk["source_file"],
                "author_year": chunk["author_year"],
                "true_page": chunk["true_page"],
                "pdf_page": chunk["pdf_page"]
            }]
        )

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(chunks)}")

    print(f"Done! Collection has {collection.count()} chunks")


if __name__ == "__main__":
    main()
```

### C.5 Vector Search

Create `scripts/search_ollama.py`:

```python
#!/usr/bin/env python3
"""Semantic search using Ollama embeddings."""

from pathlib import Path
import ollama
import chromadb

CHROMA_DIR = Path("research/chroma_db_local")
MODEL = "nomic-embed-text"

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def search_local(query: str, top_k: int = 10) -> list[dict]:
    """Search chunks using local Ollama embeddings."""
    collection = chroma_client.get_collection("rag_chunks_local")

    # Embed query locally
    response = ollama.embeddings(model=MODEL, prompt=query)
    query_embedding = response["embedding"]

    # Search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    output = []
    for i in range(len(results["ids"][0])):
        output.append({
            "chunk_id": results["ids"][0][i],
            "score": 1 - results["distances"][0][i],
            "chunk_text": results["documents"][0][i],
            **results["metadatas"][0][i]
        })

    return output


def main():
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Query: ")

    results = search_local(query)

    print(f"\nQuery: {query}\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] Score: {r['score']:.3f} | {r['author_year']}, p. {r['true_page']}")
        print(f"    {r['chunk_text'][:200]}...")
        print()


if __name__ == "__main__":
    main()
```

---

## Part 8: Agentic Search & Synthesis

### 8.1 Agentic Search Flow

```
User Question
    |
    v
+-----------------------------------+
| STEP 1: Initial Search            |
| - Parse question for key terms    |
| - Run regular search (A/B/C)      |
| - Collect top-k results           |
+-----------------------------------+
    |
    v
+-----------------------------------+
| STEP 2: Agentic Refinement        |
| - Agent analyzes initial results  |
| - Identifies gaps in coverage     |
| - Runs additional targeted search |
| - Iterates until sufficient       |
+-----------------------------------+
    |
    v
+-----------------------------------+
| STEP 3: Synthesis with Citations  |
| - Agent synthesizes all findings  |
| - Each claim traced to source     |
| - Output: page + paragraph        |
+-----------------------------------+
    |
    v
Answer with Full Citations
```

### 8.2 Agentic Query Script

Create `scripts/agentic_query.py`:

```python
#!/usr/bin/env python3
"""
Agentic RAG: Search + Refine + Synthesize with full citations.
"""

import subprocess
import shutil
import json
import re
from pathlib import Path
from dataclasses import dataclass

# Import the appropriate search function based on path
# Uncomment ONE of these:
from search_chunks import search_chunks as search_fn  # Path A
# from search_openai import search_semantic as search_fn  # Path B
# from search_ollama import search_local as search_fn  # Path C


@dataclass
class Citation:
    author_year: str
    true_page: str
    paragraph_locator: str
    exact_text: str
    source_file: str


@dataclass
class AgenticResult:
    answer: str
    citations: list[Citation]
    search_log: list[dict]


class AgenticRAG:
    def __init__(self, max_iterations: int = 3, top_k_initial: int = 15, top_k_refine: int = 10):
        self.max_iterations = max_iterations
        self.top_k_initial = top_k_initial
        self.top_k_refine = top_k_refine
        self.search_log = []

    def call_claude(self, prompt: str) -> str:
        """Call Claude CLI."""
        claude_cmd = shutil.which("claude") or "claude"
        result = subprocess.run(
            [claude_cmd, "-p", "--output-format", "text", "--model", "sonnet"],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120
        )
        return result.stdout.strip()

    def extract_search_terms(self, question: str) -> list[str]:
        """Extract search terms from question."""
        prompt = f'''Extract 3-5 key search terms from this question.
Return as JSON array of strings.

Question: {question}

Output (JSON array only):'''

        response = self.call_claude(prompt)
        try:
            start = response.find("[")
            end = response.rfind("]") + 1
            return json.loads(response[start:end])
        except:
            # Fallback: split question into words
            return [w for w in re.findall(r'\w+', question.lower()) if len(w) > 3]

    def search(self, terms: list[str], top_k: int) -> list[dict]:
        """Execute search and log it."""
        query = " ".join(terms)
        results = search_fn(query, top_k=top_k)
        self.search_log.append({"query": query, "results": len(results)})
        return results

    def analyze_gaps(self, question: str, chunks: list[dict]) -> list[str]:
        """Identify gaps in current results and suggest refinement queries."""
        chunks_summary = "\n".join([
            f"- {c['author_year']}: {c['chunk_text'][:200]}..."
            for c in chunks[:10]
        ])

        prompt = f'''Analyze if these search results adequately answer the question.

Question: {question}

Current Results:
{chunks_summary}

If there are gaps, suggest 1-3 additional search queries.
If results are sufficient, return empty array.

Output (JSON array of search query strings):'''

        response = self.call_claude(prompt)
        try:
            start = response.find("[")
            end = response.rfind("]") + 1
            return json.loads(response[start:end])
        except:
            return []

    def synthesize(self, question: str, chunks: list[dict]) -> tuple[str, list[Citation]]:
        """Synthesize answer with citations."""
        chunks_text = "\n\n".join([
            f"[CHUNK {i+1}]\nSource: {c['author_year']}, p. {c['true_page']}\nFile: {c.get('source_file', 'unknown')}\nText: {c['chunk_text']}"
            for i, c in enumerate(chunks[:20])
        ])

        prompt = f'''Synthesize an answer to the question using ONLY the provided chunks.
Every claim MUST have a citation number referencing a specific chunk.

Question: {question}

Available Chunks:
{chunks_text}

Format your response as:
## Answer
[Your synthesized answer with [1], [2], etc. citations]

## Citations
[1] Author Year, p. XX
    Paragraph locator: "[First sentence of the relevant paragraph]"
    Exact text: "[Verbatim quote supporting the claim]"
    Source: filename.md

[2] ...

IMPORTANT: Only cite chunks provided above. Use exact text, not paraphrases.'''

        response = self.call_claude(prompt)

        # Parse answer and citations
        answer_match = re.search(r'## Answer\s*\n(.*?)(?=## Citations|$)', response, re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else response

        citations = []
        citation_pattern = re.compile(
            r'\[(\d+)\]\s*([^\n]+?),\s*p\.\s*(\S+)\s*\n\s*Paragraph locator:\s*"([^"]+)"\s*\n\s*Exact text:\s*"([^"]+)"\s*\n\s*Source:\s*(\S+)',
            re.MULTILINE
        )

        for match in citation_pattern.finditer(response):
            citations.append(Citation(
                author_year=match.group(2).strip(),
                true_page=match.group(3).strip(),
                paragraph_locator=match.group(4).strip(),
                exact_text=match.group(5).strip(),
                source_file=match.group(6).strip()
            ))

        return answer, citations

    def query(self, question: str) -> AgenticResult:
        """Execute full agentic query."""
        self.search_log = []
        all_chunks = []
        seen_ids = set()

        # Step 1: Initial search
        initial_terms = self.extract_search_terms(question)
        results = self.search(initial_terms, self.top_k_initial)

        for chunk in results:
            if chunk.get("chunk_id") not in seen_ids:
                all_chunks.append(chunk)
                seen_ids.add(chunk.get("chunk_id"))

        # Step 2: Refinement loop
        for iteration in range(self.max_iterations):
            gap_queries = self.analyze_gaps(question, all_chunks)

            if not gap_queries:
                break

            for gap_query in gap_queries:
                terms = gap_query.split()
                results = self.search(terms, self.top_k_refine)

                for chunk in results:
                    if chunk.get("chunk_id") not in seen_ids:
                        all_chunks.append(chunk)
                        seen_ids.add(chunk.get("chunk_id"))

        # Step 3: Synthesize
        answer, citations = self.synthesize(question, all_chunks)

        return AgenticResult(
            answer=answer,
            citations=citations,
            search_log=self.search_log
        )


def main():
    import sys
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Question: ")

    rag = AgenticRAG(max_iterations=3)
    result = rag.query(question)

    print("\n" + "="*60)
    print("ANSWER")
    print("="*60)
    print(result.answer)

    print("\n" + "="*60)
    print("CITATIONS")
    print("="*60)
    for i, c in enumerate(result.citations, 1):
        print(f"\n[{i}] {c.author_year}, p. {c.true_page}")
        print(f"    Paragraph: \"{c.paragraph_locator}\"")
        print(f"    Text: \"{c.exact_text[:200]}...\"")
        print(f"    Source: {c.source_file}")

    print("\n" + "="*60)
    print("SEARCH LOG")
    print("="*60)
    for s in result.search_log:
        print(f"  Query: {s['query']} -> {s['results']} results")


if __name__ == "__main__":
    main()
```

### 8.3 Usage

```bash
python scripts/agentic_query.py "What are the main challenges of deploying machine learning in production?"
```

### 8.4 Example Output

```
============================================================
ANSWER
============================================================
Machine learning deployment faces three primary challenges. First, model
monitoring requires continuous tracking of prediction quality [1]. Second,
data drift occurs when input distributions change over time, degrading
model performance [2]. Third, infrastructure complexity increases with
model scale [3].

============================================================
CITATIONS
============================================================

[1] Chen 2023, p. 45
    Paragraph: "Production ML systems require monitoring..."
    Text: "Model monitoring must track prediction accuracy, latency,
    and throughput in real-time to detect degradation before user impact..."
    Source: Chen_2023_MLOps_Guide.md

[2] Sculley 2015, p. 12
    Paragraph: "Technical debt in ML systems..."
    Text: "Data drift represents a fundamental challenge where the
    statistical properties of model inputs change over time..."
    Source: Sculley_2015_Technical_Debt.md

[3] Amershi 2019, p. 8
    Paragraph: "Large-scale deployment requires..."
    Text: "Infrastructure complexity grows nonlinearly with model
    scale, requiring specialized orchestration and resource management..."
    Source: Amershi_2019_SE_for_ML.md

============================================================
SEARCH LOG
============================================================
  Query: machine learning deployment production challenges -> 15 results
  Query: model monitoring drift -> 8 results
```

---

## Script Templates Summary

| Script | Purpose | Path |
|--------|---------|------|
| `extract_pdfs.py` | PDF to markdown | All |
| `smart_chunk_claude.py` | Semantic chunking | All |
| `add_keywords.py` | Keyword extraction | A |
| `validate_search.py` | Search quality | A |
| `search_chunks.py` | Keyword search | A |
| `generate_embeddings_openai.py` | OpenAI embeddings | B |
| `search_openai.py` | Vector search (OpenAI) | B |
| `generate_embeddings_ollama.py` | Local embeddings | C |
| `search_ollama.py` | Vector search (local) | C |
| `agentic_query.py` | Agentic RAG | All |

---

## Quick Reference

### Path Comparison

| Path | Setup | Cost | Speed | Best For |
|------|-------|------|-------|----------|
| **A. CSV Keywords** | Python + Claude CLI | Free | Fast | Citation work |
| **B. OpenAI** | + API key + ChromaDB | ~$0.02/1M tokens | Medium | Semantic search |
| **C. Ollama** | + Ollama + model | Free | Slow | Offline work |

### Citation Format

All paths output citations as:
```
Author Year, p. XX
Paragraph locator: "[First sentence of paragraph]"
Exact text: "[Verbatim source text]"
Source file: filename.md
```

---

*Created: 2025-12-26*
*Adapted from: literature_search_process.md*
