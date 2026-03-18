#!/usr/bin/env python3
"""
local_peer_review.py — Peer-review report generator using any OpenAI-compatible LLM.

Reads a manuscript (.tex, .pdf, or .docx) plus a folder of cited PDFs,
verifies citation claims, runs adversarial probes, and writes a structured
referee report.

Works with a LOCAL model (no internet required for inference):
    Ollama:    ollama serve  +  --base-url http://localhost:11434/v1
    LM Studio: start local server  +  --base-url http://localhost:1234/v1

Or with a CLOUD API (no local GPU required):
    Groq (free):  --base-url https://api.groq.com/openai/v1
                  --api-key gsk_...  --model llama-3.3-70b-versatile
    OpenAI:       --api-key sk-...   --model gpt-4o-mini
    OpenRouter:   --base-url https://openrouter.ai/api/v1
                  --api-key sk-or-...  --model meta-llama/llama-3.1-8b-instruct:free

Supported manuscript formats:
    .tex   — LaTeX source with a companion .bib file (full citation metadata)
    .pdf   — PDF manuscript: full text extracted, references section parsed by
             LLM to recover author/year/title for every cited paper, then
             matched against PDFs in the references folder — no .bib needed
    .docx  — Word document with Zotero or Mendeley citations (field codes parsed
             to extract full CSL metadata; no .bib file needed)

Requirements (install once):
    pip install pypdf bibtexparser openai rich python-docx

Usage:
    python local_peer_review.py paper.tex  --pdf-folder ./cited_pdfs/
    python local_peer_review.py paper.docx --pdf-folder ./cited_pdfs/
    python local_peer_review.py paper.pdf  --pdf-folder ./cited_pdfs/

    # Groq (free cloud API, no local GPU needed)
    python local_peer_review.py paper.tex --pdf-folder ./refs/ \\
        --base-url https://api.groq.com/openai/v1 \\
        --api-key gsk_YOUR_KEY --model llama-3.3-70b-versatile \\
        --context-tokens 131072

    # OpenAI
    python local_peer_review.py paper.tex --pdf-folder ./refs/ \\
        --api-key sk-YOUR_KEY --model gpt-4o-mini --context-tokens 128000

    # Ollama (local)
    python local_peer_review.py paper.tex --pdf-folder ./refs/ \\
        --model llama3.1:8b  # default, no extra flags needed

    # LM Studio (local)
    python local_peer_review.py paper.tex --pdf-folder ./refs/ \\
        --base-url http://localhost:1234/v1 --api-key lm-studio
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

# ─── Optional rich output ─────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn
    _console = Console()
    def cprint(msg, style=""):
        _console.print(msg)
    HAS_RICH = True
except ImportError:
    def cprint(msg, style=""):
        # Strip rich markup tags for plain output
        clean = re.sub(r'\[/?[a-zA-Z_ ]+\]', '', str(msg))
        print(clean)
    HAS_RICH = False

# ─── Required dependencies ────────────────────────────────────────────────────
def _require(module_name, install_hint):
    try:
        return __import__(module_name)
    except ImportError:
        print(f"ERROR: '{module_name}' not found. Install with: {install_hint}")
        sys.exit(1)

pypdf = _require('pypdf', 'pip install pypdf')
bibtexparser = _require('bibtexparser', 'pip install bibtexparser')
openai_mod = _require('openai', 'pip install openai')
from openai import OpenAI


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BibEntry:
    key: str
    title: str = ""
    authors: str = ""
    year: str = ""

@dataclass
class CitationClaim:
    sentence: str
    key: str
    claim_summary: str
    tier: int = 2   # 1 = quantitative, 2 = methodological

@dataclass
class VerificationResult:
    key: str
    claim_summary: str
    verdict: str        # Supported | Partially supported | Not supported | Cannot determine (...)
    evidence: str
    pdf_path: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# PDF / TeX text extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_pdf_text(pdf_path: str, max_chars: int = 8000) -> tuple[str, bool]:
    """
    Extract text from a PDF file. Returns (text, success).

    Uses a smart extraction strategy for academic papers:
      - First 50% of max_chars: abstract + introduction
      - Next 30%: results/discussion (middle of paper)
      - Last 20%: conclusion
    """
    try:
        reader = pypdf.PdfReader(pdf_path)
        if not reader.pages:
            return "", False

        pages_text = []
        for page in reader.pages:
            try:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
            except Exception:
                pages_text.append("")

        full_text = "\n".join(pages_text).strip()
        if not full_text:
            return "", False          # Scanned / image-only PDF

        if len(full_text) <= max_chars:
            return full_text, True

        # Smart chunking
        n = len(full_text)
        head  = full_text[: max_chars // 2]
        mid_s = int(n * 0.50)
        mid   = full_text[mid_s : mid_s + max_chars * 3 // 10]
        tail  = full_text[-(max_chars // 5):]
        combined = f"{head}\n\n[...]\n\n{mid}\n\n[...]\n\n{tail}"
        return combined, True

    except Exception as e:
        return f"PDF read error: {e}", False


def extract_full_pdf_text(pdf_path: str) -> tuple[str, bool]:
    """
    Extract ALL text from a PDF with no character limit.
    Used for the manuscript itself so the references section is not lost.
    Returns (full_text, success).
    """
    try:
        reader = pypdf.PdfReader(pdf_path)
        if not reader.pages:
            return "", False
        pages_text = []
        for page in reader.pages:
            try:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
            except Exception:
                pages_text.append("")
        full_text = "\n".join(pages_text).strip()
        return (full_text, bool(full_text))
    except Exception as e:
        return f"PDF read error: {e}", False


# Reference heading patterns used in astrophysics journals
_REF_HEADING_RE = re.compile(
    r'\n\s*(?:REFERENCES?|BIBLIOGRAPHY|WORKS\s+CITED|LITERATURE\s+CITED'
    r'|REFERENCES\s+AND\s+NOTES?|CITED\s+LITERATURE)\s*\n',
    re.IGNORECASE,
)


def find_references_section(full_text: str) -> str:
    """
    Locate and return the reference list from a PDF's full text.

    Searches for standard section headings ("References", "Bibliography", etc.)
    and returns everything from the last such heading to the end of the document.
    Returns an empty string if no heading is found.
    """
    # Find the last match — avoids false positives like "see references above"
    matches = list(_REF_HEADING_RE.finditer(full_text))
    if not matches:
        # Fallback: if the last 25 % of the text looks like a numbered list,
        # use it directly (many PDFs lose heading formatting during extraction)
        tail = full_text[int(len(full_text) * 0.75):]
        numbered = re.search(r'\n\s*[\[（]?1[\]）]?\s+\w', tail)
        if numbered:
            return tail[numbered.start():]
        return ""

    last_match = matches[-1]
    return full_text[last_match.end():]


_PARSE_REFS_SYS = """\
You are a precise reference-list parser. Given a bibliography section from an \
academic paper, output a JSON array where each element represents one reference.

For EACH reference extract:
  "key"     : BibTeX-style key — first author surname + year, e.g. "Smith2020".
              For two authors use both surnames: "SmithJones2020".
              Append "a","b",... if two refs share the same key.
  "authors" : first author surname only, followed by "et al." if >1 author
  "year"    : 4-digit publication year (string)
  "title"   : full title of the paper or book (omit journal name)

Rules:
- Output ONLY the JSON array — no prose, no markdown fences.
- If a field cannot be determined, use an empty string "".
- Skip entries that are clearly not references (page headers, footnotes).
- Preserve the order of the reference list.

Example output:
[
  {"key":"Cautun2014","authors":"Cautun et al.","year":"2014",
   "title":"NEXUS: tracing the cosmic web connection"},
  {"key":"Smith2020","authors":"Smith et al.","year":"2020",
   "title":"Galaxy filaments in the SDSS"}
]
"""


def parse_refs_with_llm(
    client: OpenAI,
    model: str,
    refs_text: str,
    context_tokens: int = 8192,
) -> dict[str, BibEntry]:
    """
    Use the LLM to parse a raw reference-list string into BibEntry objects.

    Splits long reference lists into batches that fit the context window,
    merges results, and resolves duplicate keys.
    Returns a dict of {generated_key: BibEntry}.
    """
    if not refs_text.strip():
        return {}

    # Budget: leave ~2k tokens for system prompt + response; rest for refs
    # ~4 chars per token as a rough estimate
    chars_per_batch = max(2000, (context_tokens - 2048) * 4)

    # Split on blank lines or numbered-list boundaries to keep refs intact
    split_re = re.compile(r'\n(?=\s*[\[（(]?\d+[\]）)]?\.?\s+[A-Z])')
    ref_blocks = split_re.split(refs_text)
    if len(ref_blocks) == 1:
        # No numbered list — split on double newlines
        ref_blocks = re.split(r'\n{2,}', refs_text)

    batches: list[str] = []
    current = ""
    for block in ref_blocks:
        if len(current) + len(block) > chars_per_batch and current:
            batches.append(current.strip())
            current = block
        else:
            current += "\n" + block
    if current.strip():
        batches.append(current.strip())

    all_items: list[dict] = []
    for i, batch in enumerate(batches, 1):
        if len(batches) > 1:
            cprint(f"    Parsing references batch {i}/{len(batches)}...")
        prompt = (
            f"Parse this reference list into a JSON array:\n\n"
            f"---\n{batch}\n---\n\nOutput JSON array only."
        )
        response = llm(client, model, _PARSE_REFS_SYS, prompt,
                       max_tokens=2000, temperature=0.0)
        parsed = parse_json_from_response(response)
        if isinstance(parsed, list):
            all_items.extend(parsed)
        # If the LLM returns a dict (single item), wrap it
        elif isinstance(parsed, dict):
            all_items.append(parsed)

    # Build BibEntry dict, resolving key collisions
    bib_entries: dict[str, BibEntry] = {}
    used_keys: set[str] = set()

    for item in all_items:
        if not isinstance(item, dict):
            continue
        raw_key = re.sub(r'[^A-Za-z0-9]', '', item.get('key', ''))
        if not raw_key:
            continue

        # Deduplicate key
        key = raw_key
        n = 0
        while key in used_keys:
            n += 1
            # Strip any existing trailing letter suffix before adding new one
            base = re.sub(r'[a-z]$', '', raw_key)
            key = f"{base}{chr(ord('a') + n - 1)}"
        used_keys.add(key)

        bib_entries[key] = BibEntry(
            key=key,
            title=item.get('title', ''),
            authors=item.get('authors', ''),
            year=str(item.get('year', '')),
        )

    return bib_entries


def extract_tex_text(tex_path: str) -> str:
    with open(tex_path, encoding='utf-8', errors='replace') as f:
        return f.read()


# ─────────────────────────────────────────────────────────────────────────────
# .docx extraction — Zotero and Mendeley citation field codes
#
# Both Zotero and Mendeley embed full CSL JSON inside Word field codes:
#   Zotero:   ADDIN ZOTERO_ITEM CSL_CITATION {...}
#   Mendeley: ADDIN CSL_CITATION {...}            (old desktop and new Cite)
#
# The JSON lives in w:instrText elements between a w:fldChar[@fldCharType='begin']
# and w:fldChar[@fldCharType='separate']. It can be split across multiple
# w:instrText runs, so we concatenate them before parsing.
# ─────────────────────────────────────────────────────────────────────────────

def _fld_char_type(elem) -> str:
    """Return fldCharType attribute value ('begin'/'separate'/'end') or ''."""
    for attr, val in elem.attrib.items():
        if attr.endswith('fldCharType'):
            return val
    return ''


def _collect_docx_fields(para_elem) -> list[str]:
    """
    Walk a paragraph element and return the instruction text of every field
    code within it. Correctly handles JSON split across multiple w:instrText runs.
    """
    fields: list[str] = []
    instr_parts: list[str] = []
    in_field = False
    past_separate = False

    for elem in para_elem.iter():
        local = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

        if local == 'fldChar':
            ftype = _fld_char_type(elem)
            if ftype == 'begin':
                in_field = True
                past_separate = False
                instr_parts = []
            elif ftype == 'separate':
                past_separate = True          # stop collecting instrText
            elif ftype == 'end':
                if instr_parts:
                    fields.append(''.join(instr_parts))
                instr_parts = []
                in_field = False
                past_separate = False

        elif local == 'instrText' and in_field and not past_separate:
            if elem.text:
                instr_parts.append(elem.text)

    return fields


def _parse_csl_json(instr_text: str) -> Optional[dict]:
    """
    Parse the CSL JSON blob from a Zotero or Mendeley field instruction.
    Returns None if this is not a recognised citation field.

    Recognised prefixes:
        ADDIN ZOTERO_ITEM CSL_CITATION {...}   (Zotero)
        ADDIN CSL_CITATION {...}               (Mendeley old desktop & new Cite)
    """
    instr = instr_text.strip()
    is_zotero   = 'ADDIN ZOTERO_ITEM CSL_CITATION' in instr
    is_mendeley = bool(re.match(r'ADDIN\s+CSL_CITATION', instr))
    if not (is_zotero or is_mendeley):
        return None

    brace = instr.find('{')
    if brace == -1:
        return None

    json_str = instr[brace:]
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # Recovery: trim trailing garbage and retry
        last = json_str.rfind('}')
        if last != -1:
            try:
                return json.loads(json_str[:last + 1])
            except json.JSONDecodeError:
                pass
    return None


def _stable_id(item_data: dict) -> str:
    """
    Stable de-duplication key for a CSL item.
    Prefers DOI (unique across all papers); falls back to normalised title + year.
    """
    doi = item_data.get('DOI', '').strip().lower()
    if doi:
        return f"doi:{doi}"
    title = _norm(item_data.get('title', ''))[:40]
    issued = item_data.get('issued', {}).get('date-parts', [['']])
    year = str(issued[0][0]) if issued and issued[0] else ''
    return f"title:{title}:{year}"


def _csl_to_bib_key(item_data: dict, used: set[str]) -> str:
    """
    Generate a BibTeX-style key (e.g. 'Smith2020') from a CSL item.
    Appends 'a', 'b', ... to resolve collisions.
    """
    authors = item_data.get('author', item_data.get('editor', []))
    if authors:
        surname = authors[0].get('family', authors[0].get('literal', 'Unknown'))
        surname = re.sub(r'[^a-zA-Z]', '', surname)[:20].capitalize() or 'Unknown'
    else:
        surname = 'Unknown'

    issued = item_data.get('issued', {}).get('date-parts', [['']])
    year = str(issued[0][0]) if issued and issued[0] else ''

    base = f"{surname}{year}"
    key  = base
    n    = 0
    while key in used:
        n += 1
        key = f"{base}{chr(ord('a') + n - 1)}"
    used.add(key)
    return key


def _csl_to_bib_entry(key: str, item_data: dict) -> BibEntry:
    """Convert a CSL itemData dict to a BibEntry."""
    authors = item_data.get('author', item_data.get('editor', []))
    if authors:
        surnames = [a.get('family', a.get('literal', '')) for a in authors if a]
        surnames = [s for s in surnames if s]
        author_str = surnames[0] if len(surnames) == 1 else f"{surnames[0]} et al."
    else:
        author_str = ''

    issued = item_data.get('issued', {}).get('date-parts', [['']])
    year = str(issued[0][0]) if issued and issued[0] else ''

    return BibEntry(
        key=key,
        title=item_data.get('title', ''),
        authors=author_str,
        year=year,
    )


def extract_docx_data(docx_path: str) -> tuple[str, dict[str, BibEntry]]:
    """
    Extract manuscript text and bibliography from a .docx file.

    Parses Zotero (ADDIN ZOTERO_ITEM CSL_CITATION) and Mendeley
    (ADDIN CSL_CITATION) field codes from the Word XML to recover the
    full CSL citation metadata (title, author, year, DOI) for every
    cited paper — no .bib file required.

    Returns:
        text        — manuscript text with \\citep{Key} markers inserted
                      at every citation point (compatible with the existing
                      regex and LLM claim-extraction pipeline)
        bib_entries — dict[generated_key → BibEntry] built from field codes

    Notes:
        • python-docx is imported lazily (optional dependency).
        • If Zotero/Mendeley citations were "unlinked" (via Accept All Changes
          or Zotero → Unlink Citations), field codes are gone and bib_entries
          will be empty. The plain text is still returned for the report.
        • Numeric citation styles ([1], [2,3]) cannot be matched back to
          specific papers; author-year styles work automatically.
    """
    try:
        from docx import Document as DocxDocument
    except ImportError:
        cprint("[red]ERROR: python-docx not installed.[/red]")
        cprint("  Install with:  pip install python-docx")
        cprint("  Or run:        uv add python-docx")
        sys.exit(1)

    doc = DocxDocument(docx_path)

    # Yield every paragraph including those inside table cells
    def all_paragraphs():
        yield from doc.paragraphs
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    yield from cell.paragraphs

    # ── Pass 1: collect every unique cited item across the whole document ─────
    # Maps stable_id → (item_data, first_seen_order)
    seen: dict[str, tuple[dict, int]] = {}
    order = 0
    for para in all_paragraphs():
        for instr in _collect_docx_fields(para._p):
            csl = _parse_csl_json(instr)
            if csl is None:
                continue
            for ci in csl.get('citationItems', []):
                idata = ci.get('itemData', {})
                if not idata:
                    continue
                sid = _stable_id(idata)
                if sid not in seen:
                    seen[sid] = (idata, order)
                    order += 1

    # ── Build BibEntry dict in document order ────────────────────────────────
    sorted_items = sorted(seen.values(), key=lambda x: x[1])
    used_keys:  set[str] = set()
    sid_to_key: dict[str, str] = {}
    bib_entries: dict[str, BibEntry] = {}

    for idata, _ in sorted_items:
        sid = _stable_id(idata)
        key = _csl_to_bib_key(idata, used_keys)
        sid_to_key[sid] = key
        bib_entries[key] = _csl_to_bib_entry(key, idata)

    # ── Pass 2: re-walk document, emit text with \citep{Key} placeholders ─────
    def para_text_with_markers(para_elem) -> str:
        parts:       list[str] = []
        instr_parts: list[str] = []
        field_keys:  list[str] = []
        in_field   = False
        past_sep   = False

        for elem in para_elem.iter():
            local = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

            if local == 'fldChar':
                ftype = _fld_char_type(elem)
                if ftype == 'begin':
                    in_field   = True
                    past_sep   = False
                    instr_parts = []
                    field_keys  = []
                elif ftype == 'separate':
                    past_sep = True
                    # Resolve instruction to bib keys now
                    instr = ''.join(instr_parts).strip()
                    csl = _parse_csl_json(instr)
                    if csl is not None:
                        for ci in csl.get('citationItems', []):
                            idata = ci.get('itemData', {})
                            if idata:
                                k = sid_to_key.get(_stable_id(idata))
                                if k:
                                    field_keys.append(k)
                elif ftype == 'end':
                    if field_keys:
                        # Emit LaTeX-style marker (replaces the display text)
                        parts.append(f"\\citep{{{','.join(field_keys)}}}")
                    in_field  = False
                    past_sep  = False
                    instr_parts = []
                    field_keys  = []

            elif local == 'instrText' and in_field and not past_sep:
                if elem.text:
                    instr_parts.append(elem.text)

            elif local == 't':
                # Regular text: include unless it is the rendered display text
                # of a citation field we are replacing with \citep{...}
                skip = in_field and past_sep and bool(field_keys)
                if not skip and elem.text:
                    parts.append(elem.text)

        return ''.join(parts)

    text_parts = [para_text_with_markers(p._p) for p in all_paragraphs()]
    return '\n'.join(text_parts), bib_entries


# ─────────────────────────────────────────────────────────────────────────────
# BibTeX parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_bib_file(bib_path: str) -> dict[str, BibEntry]:
    """Parse .bib file. Supports bibtexparser v1 and v2."""
    entries: dict[str, BibEntry] = {}
    try:
        with open(bib_path, encoding='utf-8', errors='replace') as f:
            content = f.read()

        # Try v1 API first
        try:
            import bibtexparser
            from io import StringIO
            db = bibtexparser.load(StringIO(content))
            raw_entries = db.entries
        except Exception:
            # Try v2 API
            db = bibtexparser.parse(content)
            raw_entries = [dict(e.fields_dict) | {'ID': e.key} for e in db.entries]

        for entry in raw_entries:
            key = entry.get('ID', '')
            authors = str(entry.get('author', entry.get('editor', '')))
            authors = authors.replace('{', '').replace('}', '')
            if ' and ' in authors:
                first = authors.split(' and ')[0].strip()
                authors = first.split(',')[0].strip() + ' et al.'
            title = str(entry.get('title', '')).replace('{', '').replace('}', '')
            entries[key] = BibEntry(
                key=key,
                title=title,
                authors=authors,
                year=str(entry.get('year', '')),
            )
    except Exception as e:
        cprint(f"[yellow]Warning: .bib parse error: {e}[/yellow]")
    return entries


# ─────────────────────────────────────────────────────────────────────────────
# PDF index: match bib keys to local PDF files
# ─────────────────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    """Lowercase alphanumeric only — for fuzzy filename matching."""
    return re.sub(r'[^a-z0-9]', '', s.lower())

def build_pdf_index(
    pdf_folder: str,
    bib_entries: dict[str, BibEntry],
) -> tuple[dict[str, str], list[str], list[str]]:
    """
    Match every bib key to a PDF file.

    Strategy order (stops at first match):
      1. Exact key match: BibKey.pdf  (most reliable)
      2. Key substring:  filename contains the key (stripped)
      3. Author + year:  filename contains both author surname and year
      4. Title words:    filename contains 2+ words from the title

    Returns:
      matched       = {bib_key: pdf_path}
      unmatched_keys = [keys with no PDF found]
      unmatched_pdfs = [PDF paths not matched to any key]
    """
    folder = Path(pdf_folder)
    pdf_files = list(folder.glob("**/*.pdf"))

    # Build {normalised_stem: path} for O(1) lookup
    stem_to_path: dict[str, str] = {_norm(p.stem): str(p) for p in pdf_files}
    # Also keep list for partial-match scan
    stems: list[tuple[str, str]] = list(stem_to_path.items())   # (norm_stem, path)

    matched: dict[str, str] = {}
    used_paths: set[str] = set()

    for key, entry in bib_entries.items():
        nk = _norm(key)

        # Strategy 1 — exact key match
        if nk in stem_to_path:
            path = stem_to_path[nk]
            matched[key] = path
            used_paths.add(path)
            continue

        # Strategy 2 — key substring in filename (or vice-versa)
        found = False
        for ns, path in stems:
            if path in used_paths:
                continue
            if nk in ns or ns in nk:
                matched[key] = path
                used_paths.add(path)
                found = True
                break
        if found:
            continue

        # Strategy 3 — author surname + year in filename
        if entry.authors and entry.year:
            # Extract first author surname (handles "Smith et al." and "Smith, J.")
            surname = _norm(entry.authors.split()[0].rstrip(','))
            yr = entry.year.strip()
            for ns, path in stems:
                if path in used_paths:
                    continue
                if surname and yr and surname in ns and yr in ns:
                    matched[key] = path
                    used_paths.add(path)
                    found = True
                    break
        if found:
            continue

        # Strategy 4 — title word overlap
        if entry.title:
            title_words = [_norm(w) for w in entry.title.split() if len(w) > 4]
            for ns, path in stems:
                if path in used_paths:
                    continue
                matches = sum(1 for w in title_words if w in ns)
                if matches >= 2:
                    matched[key] = path
                    used_paths.add(path)
                    break

    unmatched_keys = [k for k in bib_entries if k not in matched]
    unmatched_pdfs = [str(p) for p in pdf_files if str(p) not in used_paths]
    return matched, unmatched_keys, unmatched_pdfs


# ─────────────────────────────────────────────────────────────────────────────
# LLM helpers
# ─────────────────────────────────────────────────────────────────────────────

def llm(client: OpenAI, model: str, system: str, user: str,
        max_tokens: int = 1024, temperature: float = 0.2) -> str:
    """Call local LLM and return text response. Returns error string on failure."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM_ERROR: {e}]"


def parse_json_from_response(text: str) -> Optional[dict | list]:
    """Extract the first JSON object or array from an LLM response."""
    # Try to find {...} or [...]
    for pattern in (r'\[.*\]', r'\{.*\}'):
        m = re.search(pattern, text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Extract citation claims from manuscript
# ─────────────────────────────────────────────────────────────────────────────

_EXTRACT_SYS = """\
You are a scientific editor extracting citation claims from an astrophysics manuscript.
For each sentence that attributes a specific claim to a citation key, output one JSON entry.

Tier 1 = quantitative claim (specific number, %, slope, threshold, ratio, mass, size)
Tier 2 = methodological claim (algorithm, dataset property, procedure, criterion)
Ignore Tier 3 (background lists, "for a review" citations, pure software citations).

Output a JSON array ONLY — no prose:
[{"key":"AuthorYear","sentence":"...full sentence...","claim":"...one-sentence summary...","tier":1}, ...]
"""

def extract_claims_llm(client: OpenAI, model: str, tex_chunk: str,
                        known_keys: list[str]) -> list[CitationClaim]:
    """Use LLM to extract citation claims from a TeX chunk."""
    keys_hint = ", ".join(known_keys[:60])
    prompt = (
        f"Known citation keys in this manuscript: {keys_hint}\n\n"
        f"Manuscript chunk:\n---\n{tex_chunk}\n---\n\n"
        "Extract Tier 1 and Tier 2 citation claims. Output JSON array only."
    )
    response = llm(client, model, _EXTRACT_SYS, prompt,
                   max_tokens=2000, temperature=0.1)
    data = parse_json_from_response(response)
    if not isinstance(data, list):
        return []

    claims = []
    for item in data:
        if not isinstance(item, dict):
            continue
        key = item.get('key', '').strip()
        tier = int(item.get('tier', 2))
        if tier <= 2 and key:
            claims.append(CitationClaim(
                sentence=item.get('sentence', ''),
                key=key,
                claim_summary=item.get('claim', ''),
                tier=tier,
            ))
    return claims


def extract_claims_regex(manuscript_text: str,
                          bib_keys: list[str]) -> list[CitationClaim]:
    """
    Fallback: regex-based claim extraction (no LLM token cost).
    Finds sentences containing \\cite commands and maps them to known bib keys.
    """
    cite_re = re.compile(r'\\cite[tp]?(?:\w*)?(?:\[[^\]]*\]){0,2}\{([^}]+)\}')
    # Split on sentence boundaries (rough for LaTeX)
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z\\])', manuscript_text)

    claims: list[CitationClaim] = []
    seen: set[tuple[str, str]] = set()

    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 20:
            continue
        for match in cite_re.finditer(sentence):
            for raw_key in match.group(1).split(','):
                key = raw_key.strip()
                if key not in bib_keys:
                    continue
                uid = (key, sentence[:60])
                if uid in seen:
                    continue
                seen.add(uid)

                # Tier 1 if sentence contains numbers or quantitative terms
                has_quant = bool(re.search(
                    r'\d[\d.,]*\s*(?:%|per\s?cent|±|Mpc|M_sun|M_☉|kpc|Gyr|h\^|dex|slope|fraction|ratio)',
                    sentence, re.IGNORECASE
                ))
                tier = 1 if has_quant else 2
                claims.append(CitationClaim(
                    sentence=sentence,
                    key=key,
                    claim_summary=f"{key}: {sentence[:120].rstrip()}",
                    tier=tier,
                ))
    return claims


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Verify each claim against a PDF excerpt
# ─────────────────────────────────────────────────────────────────────────────

_VERIFY_SYS = """\
You are a rigorous scientific fact-checker verifying whether a cited paper supports a specific claim.
Given an excerpt from the cited paper and the claim, determine the verdict.

Respond with a JSON object ONLY:
{
  "verdict": "Supported" | "Partially supported" | "Not supported" | "Cannot determine",
  "evidence": "1-2 sentence quote or summary from the paper that supports your verdict",
  "note": "optional caveat or discrepancy"
}

Rules:
- "Supported": paper clearly and directly supports the exact claim as stated.
- "Partially supported": paper discusses the topic but specific wording is imprecise or overstated.
- "Not supported": paper contradicts or does not contain the claimed result.
- "Cannot determine": excerpt is insufficient to judge (note which section would have evidence).
Be conservative — prefer Partially supported over Supported when uncertain.
"""

def verify_claim(client: OpenAI, model: str,
                 claim: CitationClaim, pdf_text: str,
                 max_pdf_chars: int = 4000) -> VerificationResult:
    """Ask the LLM to verify one claim against a PDF excerpt."""
    prompt = (
        f"CLAIM FROM MANUSCRIPT:\n\"{claim.claim_summary}\"\n\n"
        f"FULL SENTENCE:\n\"{claim.sentence[:400]}\"\n\n"
        f"EXCERPT FROM CITED PAPER ({claim.key}):\n---\n"
        f"{pdf_text[:max_pdf_chars]}\n---\n\n"
        "Does the paper support the claim? Output JSON only."
    )
    response = llm(client, model, _VERIFY_SYS, prompt,
                   max_tokens=400, temperature=0.1)

    data = parse_json_from_response(response)
    if isinstance(data, dict):
        verdict = data.get('verdict', 'Cannot determine')
        evidence = data.get('evidence', '')
    else:
        # Fallback: look for verdict keywords in raw text
        verdict = 'Cannot determine'
        for v in ('Not supported', 'Partially supported', 'Supported'):
            if v.lower() in response.lower():
                verdict = v
                break
        evidence = response[:200]

    return VerificationResult(
        key=claim.key,
        claim_summary=claim.claim_summary,
        verdict=verdict,
        evidence=evidence,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Adversarial probes
# ─────────────────────────────────────────────────────────────────────────────

_PROBES_SYS = """\
You are an expert astrophysics referee running adversarial checks on a manuscript.
For each numbered probe, reply with ONE sentence starting with either:
  PASS — [brief reason it passes]
  CONCERN — [specific issue to raise]

Output JSON only:
{"1": "PASS/CONCERN — ...", "2": "...", ..., "10": "..."}
"""

_PROBES_TEXT = """\
1. Free-parameter sensitivity: Are key results shown stable under ±factor-2 changes to all thresholds?
2. Validation: Is the method validated against a known result, reference implementation, or analytic limit?
3. Comparison sample: Is the control/comparison sample matched in mass, redshift, and environment?
4. Systematic uncertainties: Are systematics quantified separately from statistical errors?
5. Overclaimed conclusions: Do conclusions exceed what the data support? Check 'first/only/confirms/proves'.
6. Abstract consistency: Does every number in the abstract appear verbatim in Results/Discussion?
7. Reference frame / alignment: For angles, spins, alignments — is the reference direction well-defined?
8. Selection bias: Could the result arise from sample selection, classification, or exclusion choices?
9. Missing literature: Is there a closely related prior paper (simulation or observation) that is not cited?
10. Effect size vs significance: Are 'significant' results accompanied by effect sizes, not just p-values or σ?
"""

def run_probes(client: OpenAI, model: str,
               manuscript_excerpt: str) -> dict[str, str]:
    prompt = (
        f"Manuscript excerpt (first 3500 chars):\n---\n"
        f"{manuscript_excerpt[:3500]}\n---\n\n"
        f"Run these 10 adversarial probes:\n{_PROBES_TEXT}\n"
        "Output JSON only."
    )
    response = llm(client, model, _PROBES_SYS, prompt,
                   max_tokens=1200, temperature=0.2)
    data = parse_json_from_response(response)
    if isinstance(data, dict):
        return data
    return {"raw": response}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Generate referee report
# ─────────────────────────────────────────────────────────────────────────────

_REPORT_SYS = """\
You are an expert astrophysics referee writing a formal peer-review report.
Be rigorous, specific, and constructive. Reference section names, figure numbers,
or equation numbers wherever possible. Avoid vague statements.
Write in formal academic English. Follow the requested structure exactly.
"""

def generate_report_body(
    client: OpenAI,
    model: str,
    manuscript_excerpt: str,
    title: str,
    verification_results: list[VerificationResult],
    probe_results: dict[str, str],
) -> str:
    """Ask LLM to generate the main referee report sections."""

    # Compact verification summary (avoids flooding the prompt)
    ver_lines = []
    for r in verification_results[:20]:
        line = f"  [{r.verdict}] {r.key}: {r.claim_summary[:90]}"
        if r.evidence:
            line += f"\n    → {r.evidence[:80]}"
        ver_lines.append(line)
    ver_summary = "\n".join(ver_lines)

    probe_lines = []
    for k, v in probe_results.items():
        if k != 'raw':
            probe_lines.append(f"  Probe {k}: {v}")
    probe_summary = "\n".join(probe_lines[:10])

    prompt = f"""\
Paper title: {title}

Manuscript excerpt (first 2500 chars):
---
{manuscript_excerpt[:2500]}
---

Citation verification results:
{ver_summary}

Adversarial probe results:
{probe_summary}

Write a complete referee report with these sections exactly:

## Summary
[2–3 sentences: what the paper does, its main claim, and whether the approach is sound]

## Major Comments
[3–6 numbered items. Each must: (a) reference a specific location; (b) explain why it is a problem; (c) suggest what would resolve it. Include any "Not supported" citation findings.]

## Moderate Comments
[Numbered. Include "Partially supported" citation findings. Specific locations.]

## Minor Comments
[Numbered. Presentation, notation, clarity.]

## Assessment of Novelty
[Is the contribution sufficiently new? What is the closest prior work?]

## Statistical Concerns
[Methodological issues not already covered above.]

## Recommendation
[One sentence: Major Revision / Minor Revision / Accept / Reject with brief justification.]
"""

    return llm(client, model, _REPORT_SYS, prompt,
               max_tokens=3000, temperature=0.3)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5 — Build Citation Audit section
# ─────────────────────────────────────────────────────────────────────────────

def build_citation_audit(
    results: list[VerificationResult],
    unmatched_keys: list[str],
    unreadable_keys: list[str],
    matched_count: int,
    total_keys: int,
) -> str:
    supported    = [r for r in results if r.verdict == 'Supported']
    partial      = [r for r in results if r.verdict == 'Partially supported']
    not_supp     = [r for r in results if r.verdict == 'Not supported']
    cannot       = [r for r in results if 'Cannot determine' in r.verdict]

    def safe(s: str, n: int = 90) -> str:
        return s.replace('|', '/').replace('\n', ' ')[:n]

    lines = [
        "---\n",
        "## Citation Audit",
        f"*{len(results)} citation claims verified against local PDFs. "
        f"Tier 1 (quantitative) claims prioritised.*\n",
        "### PDF Matching Summary",
        "| Status | Count |",
        "|---|---|",
        f"| Matched (key → PDF) | {matched_count} |",
        f"| Unmatched keys (no PDF) | {len(unmatched_keys)} |",
        f"| Unreadable PDFs | {len(unreadable_keys)} |",
        "",
    ]
    if unmatched_keys:
        lines.append(f"**Unmatched keys**: {', '.join(unmatched_keys)}")
        lines.append("**Tip**: Rename PDFs as `<BibKey>.pdf` for automatic matching.\n")

    # Critical issues
    lines.append("### Critical Issues (Not Supported)")
    if not_supp:
        lines += [
            "| Key | Claim in manuscript | Finding | Evidence from PDF |",
            "|---|---|---|---|",
        ]
        for r in not_supp:
            lines.append(
                f"| {r.key} | {safe(r.claim_summary)} | Not supported | {safe(r.evidence)} |"
            )
    else:
        lines.append("*None found.*")
    lines.append("")

    # Partially supported
    lines.append("### Partially Supported")
    if partial:
        lines += [
            "| Key | Claim in manuscript | Note |",
            "|---|---|---|",
        ]
        for r in partial:
            lines.append(
                f"| {r.key} | {safe(r.claim_summary)} | {safe(r.evidence)} |"
            )
    else:
        lines.append("*None found.*")
    lines.append("")

    # Cannot verify
    lines.append("### Could Not Verify")
    no_pdf_items = [r for r in results if 'no PDF' in r.verdict]
    unread_items = [r for r in results if 'unreadable' in r.verdict.lower()]
    excerpt_items = [r for r in results if 'excerpt' in r.verdict.lower()]
    if no_pdf_items or unread_items or excerpt_items:
        lines += ["| Key | Reason | Tier |", "|---|---|---|"]
        for r in no_pdf_items:
            lines.append(f"| {r.key} | No PDF found | — |")
        for r in unread_items:
            lines.append(f"| {r.key} | Unreadable PDF | — |")
        for r in excerpt_items:
            lines.append(f"| {r.key} | Excerpt insufficient | — |")
    else:
        lines.append("*None.*")
    lines.append("")

    # Summary statistics
    lines += [
        "### Summary Statistics",
        "| Verdict | Count |",
        "|---|---|",
        f"| Supported | {len(supported)} |",
        f"| Partially supported | {len(partial)} |",
        f"| Not supported | {len(not_supp)} |",
        f"| Cannot determine | {len(cannot)} |",
        f"| **Total Tier 1+2 checked** | **{len(results)}** |",
    ]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Offline peer-review report generator using a local LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('manuscript',
                        help='Path to manuscript (.tex, .pdf, or .docx)')
    parser.add_argument('--pdf-folder', required=True,
                        help='Folder containing cited paper PDFs')
    parser.add_argument('--model', default='llama3.1:8b',
                        help='LLM model name (default: llama3.1:8b)')
    parser.add_argument('--base-url', default='http://localhost:11434/v1',
                        help='OpenAI-compatible API base URL. '
                             'Ollama (default): http://localhost:11434/v1 | '
                             'LM Studio: http://localhost:1234/v1 | '
                             'Groq: https://api.groq.com/openai/v1 | '
                             'OpenRouter: https://openrouter.ai/api/v1 | '
                             'OpenAI: https://api.openai.com/v1')
    parser.add_argument('--api-key', default='ollama',
                        help='API key. Use "ollama" for local Ollama, '
                             '"lm-studio" for LM Studio, or your real key '
                             'for Groq / OpenAI / OpenRouter etc.')
    parser.add_argument('--context-tokens', type=int, default=8192,
                        help='Model context window in tokens (default: 8192). '
                             'Use 32768 for 32k models, 128000 for 128k models.')
    parser.add_argument('--max-citations', type=int, default=15,
                        help='Maximum citation keys to verify (default: 15)')
    parser.add_argument('--output', default=None,
                        help='Output report path (default: auto)')
    parser.add_argument('--skip-probes', action='store_true',
                        help='Skip the 10 adversarial probes (faster)')
    parser.add_argument('--no-llm-extract', action='store_true',
                        help='Use regex claim extraction instead of LLM '
                             '(saves tokens, slightly less accurate)')
    args = parser.parse_args()

    manuscript_path = Path(args.manuscript)
    if not manuscript_path.exists():
        cprint(f"ERROR: Manuscript not found: {args.manuscript}")
        sys.exit(1)
    if not Path(args.pdf_folder).exists():
        cprint(f"ERROR: PDF folder not found: {args.pdf_folder}")
        sys.exit(1)

    # Output path
    if args.output:
        report_path = Path(args.output)
    else:
        review_dir = manuscript_path.parent / 'review'
        review_dir.mkdir(exist_ok=True)
        report_path = review_dir / 'referee_report_local_llm.md'

    # ── Connect to LLM ────────────────────────────────────────────────────────
    cprint(f"\n[bold]Connecting to local LLM:[/bold] {args.base_url}  model={args.model}")
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    # Connectivity test
    test = llm(client, args.model,
               "You are a helpful assistant.",
               "Reply with exactly the word: OK",
               max_tokens=10)
    if 'LLM_ERROR' in test:
        cprint(f"[red]ERROR: Cannot reach LLM server: {test}[/red]")
        cprint("\n── Local options ──────────────────────────────────────────────")
        cprint("  Ollama:    ollama serve  (then re-run)")
        cprint(f"             ollama pull {args.model}  (if model not yet downloaded)")
        cprint("  LM Studio: start the Local Server in the app, then pass:")
        cprint("             --base-url http://localhost:1234/v1 --api-key lm-studio")
        cprint("\n── Cloud options (no local GPU needed) ────────────────────────")
        cprint("  Groq (free):  --base-url https://api.groq.com/openai/v1")
        cprint("                --api-key gsk_YOUR_KEY --model llama-3.3-70b-versatile")
        cprint("                Sign up free at https://console.groq.com")
        cprint("  OpenAI:       --api-key sk-YOUR_KEY --model gpt-4o-mini")
        cprint("  OpenRouter:   --base-url https://openrouter.ai/api/v1")
        cprint("                --api-key sk-or-YOUR_KEY")
        cprint("                --model meta-llama/llama-3.1-8b-instruct:free")
        sys.exit(1)
    cprint(f"[green]✓ LLM connected (test response: {test[:30]})[/green]")

    # ── Read manuscript ───────────────────────────────────────────────────────
    cprint(f"\n[bold]Reading manuscript:[/bold] {manuscript_path}")
    bib_entries: dict[str, BibEntry] = {}

    if manuscript_path.suffix.lower() == '.tex':
        manuscript_text = extract_tex_text(str(manuscript_path))

        # Find companion .bib
        bib_candidates = list(manuscript_path.parent.glob('*.bib'))
        if bib_candidates:
            bib_path = bib_candidates[0]
            cprint(f"[green]✓ Found .bib:[/green] {bib_path}")
            bib_entries = parse_bib_file(str(bib_path))
            cprint(f"  {len(bib_entries)} bibliography entries")
        else:
            cprint("[yellow]Warning: No .bib file found — citation verification skipped.[/yellow]")

    elif manuscript_path.suffix.lower() == '.pdf':
        # Step 1: read the full PDF (no cap) so the references section is intact
        cprint("  Reading full PDF text...")
        full_pdf_text, ok = extract_full_pdf_text(str(manuscript_path))
        if not ok:
            cprint("[red]ERROR: Could not extract text from manuscript PDF.[/red]")
            sys.exit(1)
        cprint(f"  Full text: {len(full_pdf_text):,} characters across all pages")

        # Step 2: build the LLM-context excerpt from the front of the paper
        # (abstract + intro + methods — the part the LLM needs for the report)
        manuscript_text = extract_pdf_text(str(manuscript_path), max_chars=12000)[0]

        # Step 3: find and parse the references section
        refs_section = find_references_section(full_pdf_text)
        if refs_section:
            cprint(f"  References section found ({len(refs_section):,} chars) — parsing with LLM...")
            bib_entries = parse_refs_with_llm(
                client, args.model, refs_section, args.context_tokens
            )
            if bib_entries:
                cprint(f"[green]✓ Parsed {len(bib_entries)} references from PDF[/green]")
                preview = list(bib_entries.items())[:4]
                for k, e in preview:
                    cprint(f"    {k}  —  {e.title[:60]}")
                if len(bib_entries) > 4:
                    cprint(f"    ... and {len(bib_entries) - 4} more")
            else:
                cprint("[yellow]Warning: reference parsing returned no results.[/yellow]")
                cprint("  Citation verification will be skipped.")
                cprint("  Tip: try --model with a stronger model, or provide a .tex source.")
        else:
            cprint("[yellow]Warning: could not locate a References section in the PDF.[/yellow]")
            cprint("  This can happen with scanned PDFs or unusual section headings.")
            cprint("  Citation verification will be skipped.")

    elif manuscript_path.suffix.lower() == '.docx':
        cprint("  Format: Word document — parsing Zotero/Mendeley field codes...")
        manuscript_text, bib_entries = extract_docx_data(str(manuscript_path))
        if bib_entries:
            cprint(f"[green]✓ Extracted {len(bib_entries)} cited papers from field codes[/green]")
            preview = list(bib_entries.items())[:4]
            for k, e in preview:
                cprint(f"    {k}  —  {e.title[:60]}")
            if len(bib_entries) > 4:
                cprint(f"    ... and {len(bib_entries) - 4} more")
        else:
            cprint("[yellow]Warning: No Zotero/Mendeley field codes found.[/yellow]")
            cprint("  This happens when citations were unlinked (Zotero → Unlink Citations,")
            cprint("  or Word → Accept All Changes). Only plain text will be reviewed.")
            cprint("  Tip: Keep field codes active before running this tool.")

    else:
        cprint(f"[red]ERROR: Unsupported file type: {manuscript_path.suffix}[/red]")
        cprint("  Supported formats: .tex (with .bib), .pdf, .docx (Zotero/Mendeley)")
        sys.exit(1)

    cprint(f"  Manuscript: {len(manuscript_text):,} characters read")

    # ── Build PDF index ───────────────────────────────────────────────────────
    cprint(f"\n[bold]Building PDF index:[/bold] {args.pdf_folder}")
    matched, unmatched_keys, unmatched_pdfs = build_pdf_index(
        args.pdf_folder, bib_entries
    )
    n_pdfs = len(list(Path(args.pdf_folder).glob("**/*.pdf")))
    cprint(f"\nPDF index summary:")
    cprint(f"  PDFs found:          {n_pdfs}")
    cprint(f"  Matched (key→PDF):   {len(matched)}")
    cprint(f"  Unmatched keys:      {len(unmatched_keys)}")
    if unmatched_keys[:5]:
        preview = ', '.join(unmatched_keys[:5])
        suffix  = '...' if len(unmatched_keys) > 5 else ''
        cprint(f"    → {preview}{suffix}")
    cprint(f"  Unmatched PDFs:      {len(unmatched_pdfs)}")
    cprint(f"\nTIP: Rename PDFs as <BibKey>.pdf for 100% automatic matching.")

    # ── Extract citation claims ───────────────────────────────────────────────
    cprint(f"\n[bold]Extracting citation claims...[/bold]")

    if not bib_entries:
        claims: list[CitationClaim] = []
        cprint("  Skipped (no .bib file)")
    elif args.no_llm_extract:
        claims = extract_claims_regex(manuscript_text, list(bib_entries.keys()))
        cprint(f"  Regex extraction: {len(claims)} claims found")
    else:
        # LLM extraction in chunks (respect context window)
        chars_per_chunk = max(3000, (args.context_tokens // 4) * 4)  # ~4 chars/token
        all_claims: list[CitationClaim] = []
        n_chunks = max(1, len(manuscript_text) // chars_per_chunk + 1)
        cprint(f"  LLM extraction ({n_chunks} chunk(s))...")

        for i in range(0, len(manuscript_text), chars_per_chunk):
            chunk = manuscript_text[i : i + chars_per_chunk]
            chunk_claims = extract_claims_llm(client, args.model, chunk,
                                              list(bib_entries.keys()))
            all_claims.extend(chunk_claims)

        # Deduplicate
        seen: set[tuple[str, str]] = set()
        claims = []
        for c in all_claims:
            uid = (c.key, c.claim_summary[:50])
            if uid not in seen and c.key in bib_entries:
                seen.add(uid)
                claims.append(c)

        if not claims:
            cprint("  [yellow]LLM extraction returned nothing — falling back to regex[/yellow]")
            claims = extract_claims_regex(manuscript_text, list(bib_entries.keys()))

        cprint(f"  Found {len(claims)} claims "
               f"({sum(1 for c in claims if c.tier == 1)} Tier 1)")

    # ── Prioritise and cap claims ─────────────────────────────────────────────
    claims.sort(key=lambda c: c.tier)

    # Cap: max 3 claims per key, max max_citations unique keys (Tier 1 first)
    key_count: dict[str, int] = {}
    unique_keys: list[str] = []
    final_claims: list[CitationClaim] = []

    for c in claims:
        if c.key not in matched:
            continue                     # Skip — no PDF to verify against
        if key_count.get(c.key, 0) >= 3:
            continue                     # Already have 3 claims for this key
        if c.key not in unique_keys:
            if len(unique_keys) >= args.max_citations:
                break
            unique_keys.append(c.key)
        final_claims.append(c)
        key_count[c.key] = key_count.get(c.key, 0) + 1

    cprint(f"\n  Will verify {len(final_claims)} claims "
           f"across {len(unique_keys)} unique papers")

    # ── Extract text from each cited PDF ─────────────────────────────────────
    cprint(f"\n[bold]Reading cited PDFs...[/bold]")
    chars_per_token = 4
    max_pdf_chars = min(8000, (args.context_tokens // 3) * chars_per_token)

    pdf_texts: dict[str, str] = {}
    unreadable_keys: list[str] = []

    for key in unique_keys:
        pdf_path = matched[key]
        text, ok = extract_pdf_text(pdf_path, max_chars=max_pdf_chars)
        if ok and text.strip():
            pdf_texts[key] = text
            cprint(f"  [green]✓[/green] {key}: {len(text):,} chars  ({Path(pdf_path).name})")
        else:
            unreadable_keys.append(key)
            cprint(f"  [yellow]⚠[/yellow] {key}: unreadable PDF ({Path(pdf_path).name})")

    # ── Verify citation claims ────────────────────────────────────────────────
    cprint(f"\n[bold]Verifying {len(final_claims)} citation claims...[/bold]")
    verification_results: list[VerificationResult] = []
    verdict_icons = {
        'Supported': '[green]✓[/green]',
        'Partially supported': '[yellow]~[/yellow]',
        'Not supported': '[red]✗[/red]',
        'Cannot determine': '[dim]?[/dim]',
    }

    for i, claim in enumerate(final_claims, 1):
        if claim.key in unreadable_keys:
            r = VerificationResult(
                key=claim.key,
                claim_summary=claim.claim_summary,
                verdict='Cannot determine (unreadable PDF)',
                evidence='',
                pdf_path=matched.get(claim.key),
            )
        elif claim.key not in pdf_texts:
            r = VerificationResult(
                key=claim.key,
                claim_summary=claim.claim_summary,
                verdict='Cannot determine (no PDF)',
                evidence='',
            )
        else:
            cprint(f"  [{i}/{len(final_claims)}] Tier {claim.tier}  {claim.key}...")
            r = verify_claim(client, args.model, claim,
                             pdf_texts[claim.key], max_pdf_chars)
            r.pdf_path = matched.get(claim.key)
            icon = verdict_icons.get(r.verdict, '?')
            cprint(f"    {icon} {r.verdict}")

        verification_results.append(r)

    # ── Adversarial probes ────────────────────────────────────────────────────
    probe_results: dict[str, str] = {}
    if not args.skip_probes:
        cprint(f"\n[bold]Running 10 adversarial probes...[/bold]")
        probe_results = run_probes(client, args.model, manuscript_text)
        n_concerns = sum(1 for v in probe_results.values()
                         if 'CONCERN' in str(v).upper())
        cprint(f"  {n_concerns}/10 probes raised concerns")

    # ── Generate referee report ───────────────────────────────────────────────
    cprint(f"\n[bold]Generating referee report (this may take ~30–90 s)...[/bold]")

    title = "Unknown"
    # For .tex: look for \title{...}
    m = re.search(r'\\title\{([^}]+)\}', manuscript_text)
    if m:
        title = m.group(1).replace('\\\\', ' ').replace('\n', ' ').strip()
    # For .docx: python-docx exposes core properties
    elif manuscript_path.suffix.lower() == '.docx':
        try:
            from docx import Document as _D
            _props = _D(str(manuscript_path)).core_properties
            if _props.title and _props.title.strip():
                title = _props.title.strip()
            else:
                # Fall back to first non-empty paragraph (usually the title)
                for line in manuscript_text.splitlines():
                    line = line.strip()
                    if line and not line.startswith('\\'):
                        title = line[:120]
                        break
        except Exception:
            pass

    report_body = generate_report_body(
        client, args.model,
        manuscript_text,
        title,
        verification_results,
        probe_results,
    )

    citation_audit = build_citation_audit(
        verification_results,
        unmatched_keys,
        unreadable_keys,
        len(matched),
        len(bib_entries),
    )

    # Probe section (if not already in report body)
    probe_section = ""
    if probe_results and 'raw' not in probe_results:
        probe_section = "\n---\n\n## Adversarial Probe Results\n"
        for k, v in probe_results.items():
            probe_section += f"\n**Probe {k}**: {v}"
        probe_section += "\n"

    today = date.today().isoformat()
    header = f"""\
# Simulated Referee Report (Local LLM Review)
**Paper**: {title}
**Authors**: [see manuscript]
**Date**: {today}
**Manuscript**: {manuscript_path}
**PDF folder**: {args.pdf_folder}
**PDFs matched**: {len(matched)} / {len(bib_entries)} citation keys
**Model**: {args.model} @ {args.base_url}
**Recommendation**: see below

---

"""
    full_report = header + report_body + probe_section + "\n\n" + citation_audit

    # ── Save report ───────────────────────────────────────────────────────────
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(full_report)

    # ── Final summary ─────────────────────────────────────────────────────────
    n_supported = sum(1 for r in verification_results if r.verdict == 'Supported')
    n_partial   = sum(1 for r in verification_results if r.verdict == 'Partially supported')
    n_not_supp  = sum(1 for r in verification_results if r.verdict == 'Not supported')
    n_cannot    = sum(1 for r in verification_results if 'Cannot determine' in r.verdict)

    rec_match = re.search(r'##\s*Recommendation\s*\n(.+)', report_body)
    recommendation = rec_match.group(1).strip()[:100] if rec_match else "See report"

    print()
    print("=" * 60)
    print("=== LOCAL LLM PEER REVIEW COMPLETE ===")
    print("=" * 60)
    print(f"Report saved to: {report_path}")
    print(f"Model:           {args.model}")
    print()
    print(f"Citation audit ({len(matched)}/{len(bib_entries)} keys matched to PDFs):")
    print(f"  Supported:           {n_supported}")
    print(f"  Partially supported: {n_partial}")
    print(f"  Not supported:       {n_not_supp}  ← review these")
    print(f"  Cannot determine:    {n_cannot}  (no PDF or unreadable)")
    if probe_results:
        n_concerns = sum(1 for v in probe_results.values()
                         if 'CONCERN' in str(v).upper())
        print(f"\nAdversarial probes:  {n_concerns}/10 raised concerns")
    print(f"\nRecommendation: {recommendation}")
    print("=" * 60)
    print()
    print("Would you like help drafting responses to any of these comments,")
    print("renaming your PDFs for better matching, or focusing on a specific section?")


if __name__ == '__main__':
    main()
