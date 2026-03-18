# local-peer-review

A peer-review report generator for academic papers. Give it your manuscript
and a folder of downloaded cited papers — it verifies citation claims, runs
10 adversarial probes, and writes a structured referee report.

Works with **any OpenAI-compatible LLM**: a local model via Ollama or LM Studio
(fully offline, no API key needed), or a cloud API such as Groq, OpenAI,
OpenRouter, or Together AI (no local GPU required).

Designed for astrophysics papers but applicable to any LaTeX-based manuscript.

---

## What it does

1. **Reads your manuscript** — `.tex` (with companion `.bib`) or `.pdf`
2. **Indexes your local PDFs** — matches bib keys to downloaded PDF files using
   four progressive strategies (exact filename → substring → author+year → title words)
3. **Extracts citation claims** — finds every sentence that attributes a specific
   quantitative or methodological result to a reference; tiers by risk
4. **Verifies each claim** — reads the cited PDF and asks the local LLM whether
   the paper actually supports the claim as stated
5. **Runs 10 adversarial probes** — standard checks every referee asks:
   parameter sensitivity, validation, selection bias, overclaimed conclusions, etc.
6. **Writes a full referee report** — Major / Moderate / Minor comments, novelty
   assessment, statistical concerns, recommendation, and a complete **Citation Audit**
   table (supported / partially supported / not supported / could not verify)

The report is saved as a Markdown file alongside your manuscript.

---

## Requirements

- Python ≥ 3.11
- [uv](https://github.com/astral-sh/uv) (recommended) **or** `pip`
- A running local LLM server — [Ollama](https://ollama.com) (easiest) or
  [LM Studio](https://lmstudio.ai) or any OpenAI-compatible endpoint
- For `.docx` input: active Zotero or Mendeley citations (field codes must not
  have been unlinked — see [.docx support](#docx-support-zotero--mendeley))

---

## Installation

### Using uv (recommended — handles the virtual environment automatically)

```bash
git clone https://github.com/<your-username>/local-peer-review.git
cd local-peer-review
uv sync          # creates .venv and installs all dependencies
```

### Using pip

```bash
git clone https://github.com/<your-username>/local-peer-review.git
cd local-peer-review
pip install pypdf bibtexparser "openai>=1.0" rich python-docx
```

---

## Setting up a local LLM

### Ollama (easiest, recommended)

1. Install from [ollama.com](https://ollama.com)
2. Pull a model:

   ```bash
   ollama pull llama3.1:8b     # fast, needs ~5 GB RAM, 8k context
   ollama pull llama3.1:70b    # better quality, needs ~40 GB RAM
   ollama pull mistral:7b      # good alternative to llama3.1:8b
   ollama pull qwen2.5:14b     # strong at structured output / JSON
   ```

3. Start the server:

   ```bash
   ollama serve
   ```

   The server runs at `http://localhost:11434` by default.

### LM Studio

1. Download from [lmstudio.ai](https://lmstudio.ai)
2. Load a GGUF model in the app
3. Start the **Local Server** (runs at `http://localhost:1234` by default)
4. Pass `--base-url http://localhost:1234/v1 --api-key lm-studio` to the script

### Any OpenAI-compatible server

The script uses the standard OpenAI chat completions API, so any server that
implements `/v1/chat/completions` will work (llama.cpp server, vLLM,
text-generation-webui, Jan, etc.).

---

## Using a cloud API (no local LLM required)

If you do not have a GPU or do not want to run a local model, you can point
the tool at any cloud provider that offers an OpenAI-compatible API. The cited
PDFs are still read from your local disk — only the LLM calls go over the
network.

### Option 1 — Groq (free tier, recommended starting point)

[Groq](https://console.groq.com) offers a **free API key** with generous daily
limits (no credit card required). Inference is extremely fast because Groq uses
custom LPU hardware.

1. Sign up at [console.groq.com](https://console.groq.com) and create a free API key.
2. Run the tool:

   ```bash
   uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
       --base-url https://api.groq.com/openai/v1 \
       --api-key gsk_YOUR_GROQ_KEY \
       --model llama-3.1-8b-instant \
       --context-tokens 131072
   ```

   Recommended Groq models:

   | Model | Speed | Quality | Context |
   |---|---|---|---|
   | `llama-3.1-8b-instant` | Very fast | Good | 131 072 |
   | `llama-3.3-70b-versatile` | Fast | Excellent | 131 072 |
   | `mixtral-8x7b-32768` | Fast | Good | 32 768 |

   > The free tier rate limit is ~30 requests/min and 6 000 req/day — more than
   > enough for a single paper review.

### Option 2 — OpenAI (GPT-4o / GPT-4o-mini)

1. Get an API key from [platform.openai.com](https://platform.openai.com).
2. Run the tool (no `--base-url` needed — OpenAI is the default):

   ```bash
   uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
       --api-key sk-YOUR_OPENAI_KEY \
       --model gpt-4o-mini \
       --context-tokens 128000
   ```

   Or for the highest quality:

   ```bash
   uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
       --api-key sk-YOUR_OPENAI_KEY \
       --model gpt-4o \
       --context-tokens 128000
   ```

   Recommended OpenAI models:

   | Model | Cost (approx.) | Quality | Context |
   |---|---|---|---|
   | `gpt-4o-mini` | ~$0.01–0.05 / review | Very good | 128 000 |
   | `gpt-4o` | ~$0.20–0.50 / review | Excellent | 128 000 |

### Option 3 — OpenRouter (access Claude, Gemini, and 200+ models)

[OpenRouter](https://openrouter.ai) is a unified gateway that lets you use
Claude, Gemini, GPT-4, Llama, and many other models through a single API key.
Many models have a **free tier**.

1. Sign up at [openrouter.ai](https://openrouter.ai) and get an API key.
2. Run the tool:

   ```bash
   uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
       --base-url https://openrouter.ai/api/v1 \
       --api-key sk-or-YOUR_OPENROUTER_KEY \
       --model meta-llama/llama-3.1-70b-instruct \
       --context-tokens 131072
   ```

   Some popular OpenRouter models (use the full `provider/model` identifier):

   | Model string | Notes |
   |---|---|
   | `meta-llama/llama-3.1-8b-instruct:free` | Free tier, fast |
   | `meta-llama/llama-3.3-70b-instruct` | High quality |
   | `anthropic/claude-3.5-sonnet` | Excellent for science |
   | `google/gemini-2.0-flash-001` | Fast, long context |
   | `mistralai/mistral-7b-instruct:free` | Free tier |

### Option 4 — Together AI

[Together AI](https://www.together.ai) offers pay-as-you-go pricing with a
$1 free credit on sign-up.

```bash
uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
    --base-url https://api.together.xyz/v1 \
    --api-key YOUR_TOGETHER_KEY \
    --model meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo \
    --context-tokens 131072
```

### Comparison

| Provider | Cost | Needs sign-up | Best model for this tool |
|---|---|---|---|
| Ollama (local) | Free | No (just install) | `llama3.1:8b` or `70b` |
| LM Studio (local) | Free | No (just install) | any GGUF |
| **Groq** | **Free tier** | Yes (free) | `llama-3.3-70b-versatile` |
| OpenAI | ~$0.01–0.50/review | Yes (paid) | `gpt-4o-mini` |
| OpenRouter | Free tier / pay-per-use | Yes | `llama-3.1-8b-instruct:free` |
| Together AI | ~$0.01/review | Yes ($1 credit) | `Llama-3.1-70B-Instruct-Turbo` |

> **Recommendation if you have no local GPU:** start with **Groq** (free, fast,
> no credit card) using `llama-3.3-70b-versatile`. If you need Claude-level
> quality, use **OpenRouter** with `anthropic/claude-3.5-sonnet`.

### Keeping your API key safe

Never hard-code your API key in a script. Use an environment variable instead:

```bash
export GROQ_API_KEY="gsk_..."
uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
    --base-url https://api.groq.com/openai/v1 \
    --api-key "$GROQ_API_KEY" \
    --model llama-3.3-70b-versatile \
    --context-tokens 131072
```

Or add it to your shell profile (`~/.bashrc` or `~/.zshrc`):

```bash
export GROQ_API_KEY="gsk_..."
```

---

## .docx support — Zotero & Mendeley

When you write in Microsoft Word and manage references with Zotero or Mendeley,
every citation is stored as an invisible **field code** inside the document XML.
This tool reads those field codes directly, so it knows exactly which paper each
`(Author, Year)` in-text citation refers to — without requiring a `.bib` file.

### How it works

Both Zotero and Mendeley embed the full reference metadata (title, authors,
year, DOI, URL) as a JSON blob inside a Word field code:

| Plugin | Field code prefix |
|---|---|
| Zotero | `ADDIN ZOTERO_ITEM CSL_CITATION {...}` |
| Mendeley (old desktop & new Cite) | `ADDIN CSL_CITATION {...}` |

The JSON uses the standard [CSL (Citation Style Language)](https://github.com/citation-style-language/schema) format. The tool parses every field code in the document, extracts the CSL metadata, generates a BibTeX-style key (`Smith2020`, `Jones2019a`, etc.) for each unique paper, and injects `\citep{Smith2020}` markers into the extracted text so the rest of the pipeline is unchanged.

### Preparation checklist

Before running the tool on a `.docx` file:

1. **Keep field codes active** — do NOT use *Zotero → Edit → Unlink Citations* or
   Word's *Accept All Changes* / *Convert to Static Text*. Once field codes are
   removed, the metadata is lost. The tool will warn you if it detects this.

2. **Save as `.docx`** — the `.doc` (legacy binary) format is not supported.
   Export from Word or LibreOffice as `.docx` first.

3. **Use author-year citation style** — numeric styles like `[1]` or `[1,2]`
   still work for citation extraction, but for *claim matching* (finding which
   sentence uses which reference) the author-year style (e.g. `(Smith 2020)`)
   is much more reliable.

### Example

```bash
# Zotero-managed Word document
uv run local_peer_review.py paper.docx --pdf-folder ./cited_pdfs/

# With a larger model
uv run local_peer_review.py paper.docx --pdf-folder ./cited_pdfs/ \
    --model llama3.1:70b --context-tokens 32768
```

The tool will print a summary of every extracted citation key:

```
  Format: Word document — parsing Zotero/Mendeley field codes...
  ✓ Extracted 42 cited papers from field codes
    Smith2020  —  The large-scale structure of the Universe
    Jones2019  —  Filamentary structure in cosmological simulations
    Brown2021  —  Galaxy properties in cosmic filaments
    White2018  —  DisPerSE: a topology-based filament finder
    ... and 38 more
```

### Troubleshooting .docx citations

**"No Zotero/Mendeley field codes found"**
Citations have been unlinked. Re-insert them from your Zotero/Mendeley library
and run the tool again without unlinking.

**Some papers not detected**
This can happen if some citations were inserted manually (typed as plain text)
rather than through the plugin. Check *Zotero → Edit → Refresh* to make sure
all citations are live field codes.

**Keys look wrong (e.g. `Unknown2020` instead of `Smith2020`)**
The author name could not be parsed from the CSL JSON. This sometimes happens
for institutional authors or single-name authors. The PDF matching will still
work via the title-word strategy.

---

## Browser UI

A Gradio web interface is included. One command opens the tool in your browser —
no terminal flags to remember.

```bash
cd local-peer-review
uv run app.py
```

The browser opens automatically at `http://localhost:7860`. The UI is also
reachable from other machines on the same network at `http://<your-ip>:7860`.

### What the UI looks like

```
┌──────────────────────────┬────────────────────────────────────────┐
│  1 · Manuscript          │  Progress                              │
│  [upload .tex/.pdf/.docx]│  Connecting to Groq [llama-3.3-70b]   │
│                          │  ✓ LLM connected                       │
│  .bib file (optional)    │  Indexing 38 cited PDFs …              │
│  [upload .bib]           │  Matched: 35  Unmatched: 3             │
│                          │  Verifying 15 claims …                 │
│  2 · Cited PDFs          │  [ 1/15] ✓ Smith2020 — Supported       │
│  ┌─ Local folder ──────┐ │  [ 2/15] ~ Jones2019 — Partial …       │
│  │ /path/to/refs/      │ │  ✓ REVIEW COMPLETE                     │
│  └─────────────────────┘ │                                        │
│  ┌─ Upload PDFs ───────┐ │  Referee Report                        │
│  │ [drag and drop]     │ │  ┌──────────────────────────────────┐  │
│  └─────────────────────┘ │  │ # Simulated Referee Report       │  │
│                          │  │ ## Summary …                     │  │
│  3 · LLM                 │  │ ## Major Comments …              │  │
│  Provider  [Groq ▾]      │  │ ## Citation Audit …              │  │
│  Base URL  [auto-filled] │  └──────────────────────────────────┘  │
│  API key   [••••••••••]  │                                        │
│  Model     [llama-3.3▾]  │  ⬇ Download report (.md)              │
│  Context   [131072 ▾]    │                                        │
│                          │                                        │
│  ⚙ Advanced options ▸   │                                        │
│                          │                                        │
│  [🔍 Run Review]         │                                        │
└──────────────────────────┴────────────────────────────────────────┘
```

### Features

- **Provider presets** — select Ollama, LM Studio, Groq, OpenAI, OpenRouter,
  or Together AI from a dropdown; the base URL, default model, and context
  window are filled in automatically
- **API key field** — password-masked; used only for the current session,
  never stored to disk
- **Two PDF input modes** — type a local folder path, or drag-and-drop PDFs
  directly into the browser
- **Streaming progress log** — each pipeline step appears as it completes
  (LLM connection → manuscript read → PDF indexing → claim extraction →
  verification → probes → report generation)
- **Live report rendering** — the full referee report is rendered as formatted
  Markdown inside the browser as soon as it is generated
- **Download button** — saves the report as a `.md` file

---

## Quick start

```bash
# LaTeX manuscript
uv run local_peer_review.py paper.tex   --pdf-folder ./cited_pdfs/

# Word document with Zotero/Mendeley citations
uv run local_peer_review.py paper.docx  --pdf-folder ./cited_pdfs/

# PDF manuscript
uv run local_peer_review.py paper.pdf   --pdf-folder ./cited_pdfs/

# Or activate the venv manually and call python directly
source .venv/bin/activate
python local_peer_review.py paper.tex --pdf-folder ./cited_pdfs/
```

The report is saved to `<manuscript-dir>/review/referee_report_local_llm.md`.

---

## Usage

```
python local_peer_review.py <manuscript> --pdf-folder <folder> [options]
```

### Positional argument

| Argument | Description |
|---|---|
| `manuscript` | Path to your manuscript — `.tex` or `.pdf` |

### Options

| Option | Default | Description |
|---|---|---|
| `--pdf-folder PATH` | *(required)* | Folder containing downloaded cited-paper PDFs |
| `--model NAME` | `llama3.1:8b` | LLM model name as shown in `ollama list` |
| `--base-url URL` | `http://localhost:11434/v1` | OpenAI-compatible API base URL |
| `--api-key KEY` | `ollama` | API key (`ollama` for Ollama, `lm-studio` for LM Studio) |
| `--context-tokens N` | `8192` | Model context window in tokens — set to match your model |
| `--max-citations N` | `15` | Maximum citation keys to verify (Tier 1 prioritised) |
| `--output PATH` | auto | Custom output path for the report |
| `--skip-probes` | off | Skip the 10 adversarial probes (faster) |
| `--no-llm-extract` | off | Use regex claim extraction instead of LLM (saves tokens) |

### Examples

```bash
# LaTeX source (default: Ollama + llama3.1:8b)
uv run local_peer_review.py paper.tex  --pdf-folder ./refs/

# Word document with Zotero citations
uv run local_peer_review.py paper.docx --pdf-folder ./refs/

# Word document with Mendeley citations, larger model
uv run local_peer_review.py paper.docx --pdf-folder ./refs/ \
    --model llama3.1:70b --context-tokens 32768

# PDF manuscript (no .bib — citation verification skipped)
uv run local_peer_review.py paper.pdf  --pdf-folder ./refs/

# LM Studio instead of Ollama
uv run local_peer_review.py paper.docx --pdf-folder ./refs/ \
    --base-url http://localhost:1234/v1 --api-key lm-studio

# Fast mode: skip LLM extraction and adversarial probes
uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
    --no-llm-extract --skip-probes

# Custom output path
uv run local_peer_review.py paper.tex --pdf-folder ./refs/ \
    --output ~/reviews/my_paper_review.md
```

---

## PDF naming

The fastest and most reliable way to get full citation coverage is to name each
downloaded PDF after its BibTeX key:

```
Cautun2014.pdf
GalarragaEspinosa2024.pdf
Kuchner2020.pdf
Malavasi2023.pdf
```

The matching algorithm works through four strategies in order, stopping at the
first match:

| Strategy | Example match |
|---|---|
| **1. Exact key match** | `Cautun2014.pdf` → key `Cautun2014` |
| **2. Key substring** | `cautun_2014_cosmic_web.pdf` contains `cautun2014` |
| **3. Author + year** | `cautun_2014.pdf` contains both surname and year |
| **4. Title word overlap** | filename shares ≥ 2 significant words with the bib entry title |

When a key cannot be matched to any PDF, the claim is marked
`Cannot determine (no PDF)` in the Citation Audit — no verification attempt is made.

---

## Output

The report is a Markdown file with this structure:

```
# Simulated Referee Report (Local LLM Review)

## Summary
## Major Comments
## Moderate Comments
## Minor Comments
## Assessment of Novelty
## Statistical Concerns
## Adversarial Probe Results     ← 10 checks every referee asks
## Recommendation

---

## Citation Audit
  ### PDF Matching Summary
  ### Critical Issues (Not Supported)
  ### Partially Supported
  ### Could Not Verify
  ### Summary Statistics
```

Citation findings are **cross-escalated** into the comment sections: a
`Not supported` finding on a key result becomes a Major Comment; a
`Partially supported` finding on a quantitative claim becomes a Moderate Comment.

---

## Citation claim tiers

The tool prioritises claims by the risk they carry if wrong:

| Tier | Type | Examples | Action |
|---|---|---|---|
| **1** | Quantitative | Specific numbers, percentages, slopes, thresholds | Always verified (up to `--max-citations` keys) |
| **2** | Methodological | Algorithm details, dataset size/resolution, criteria | Verified if capacity remains |
| **3** | Background | Lists of ≥4 papers, review citations, software | Skipped |

---

## Verdict labels

| Label | Meaning |
|---|---|
| `Supported` | Paper clearly and directly supports the claim as stated |
| `Partially supported` | Paper discusses the topic but specific wording is imprecise or overstated |
| `Not supported` | Paper contradicts the claim or does not contain the attributed result |
| `Cannot determine (no PDF)` | No PDF found for this bib key |
| `Cannot determine (unreadable PDF)` | PDF is a scanned image — no extractable text |
| `Cannot determine (excerpt only)` | Relevant section was not captured in the read excerpt |

---

## Model recommendations

| Use case | Recommended model | Context flag |
|---|---|---|
| Quick check, low RAM | `llama3.1:8b` or `mistral:7b` | *(default 8192)* |
| Better quality, 16 GB RAM | `llama3.1:8b` with quantisation Q8 | `--context-tokens 8192` |
| Full quality, 40+ GB RAM | `llama3.1:70b` | `--context-tokens 32768` |
| Strong JSON output | `qwen2.5:14b` | `--context-tokens 16384` |

The `--context-tokens` value should match what your model was loaded with. A
larger context window allows more PDF text per verification call, which improves
recall of specific quantitative results buried deep in a paper.

---

## Supported input formats

| Format | Citation metadata source | Requires extra file? | Notes |
|---|---|---|---|
| `.tex` | `.bib` file (BibTeX) | Yes — `.bib` must be in same directory | Best coverage; exact keys and arXiv IDs available |
| `.docx` | Zotero / Mendeley field codes | No | Field codes must be active (not unlinked) |
| `.pdf` | References section parsed by LLM | No | Full PDF read; refs extracted and parsed automatically |

---

## PDF manuscript — automatic reference extraction

When you provide a `.pdf` as the manuscript, the tool does not just read
the text and skip citation verification. It runs a full reference-extraction
pipeline so verification works the same as for `.tex` and `.docx` input.

### How it works

```
paper.pdf
    │
    ▼
1. Extract ALL pages (no character limit)
    │
    ▼
2. Locate the References / Bibliography section
   (searches for standard headings near the end of the document;
    falls back to a numbered-list pattern if the heading is missing)
    │
    ▼
3. LLM parses each reference into structured data:
   author surname · year · title
   → generates a BibTeX-style key: Smith2020, Jones2019a, …
   (long reference lists are split into batches automatically)
    │
    ▼
4. Parsed references feed into the standard PDF-matching pipeline
   (same 4-strategy fuzzy matching used for .tex and .docx input)
    │
    ▼
5. Citation verification proceeds normally
```

### What to name your downloaded PDFs

Because there is no `.bib` file with exact keys, PDF matching relies on
**author + year** and **title word overlap**. Naming your PDFs as
`<FirstAuthorYear>.pdf` gives the best match rate:

```
Smith2020.pdf
Jones2019.pdf
Aragón-Calvo2010.pdf
```

If the names don't match, the tool will still attempt title-word matching,
but accuracy depends on how cleanly the PDF filenames reflect the paper titles.

### Limitations specific to PDF input

- **Scanned PDFs**: if the manuscript itself is a scanned image, no text can be
  extracted and the tool will exit with an error.
- **Garbled references**: some PDF producers mangle hyphenation and ligatures
  in the references section (e.g. `ﬁlament` instead of `filament`). The LLM
  handles most cases, but very garbled text may produce incorrect keys.
- **Reference style**: numbered (`[1] …`), author-year (`Smith et al. 2020 …`),
  and footnote styles are all supported. Styles that omit the title
  (e.g. some astronomy journal abbreviation-only styles) will produce entries
  with an empty `title` field, reducing title-based PDF matching.
- **Large reference lists**: lists of >80 references are automatically
  split into batches and parsed in multiple LLM calls. This costs more
  tokens but produces complete results.

---

## Limitations

- **Local LLM quality gap**: A 7–8B parameter model will miss nuances that a
  frontier model would catch. Use the largest model your hardware supports for
  best results.
- **PDF extraction**: Text-based PDFs only. Scanned images (common in older
  papers) cannot be read and are flagged as `Cannot determine (unreadable PDF)`.
- **Context budget**: Each cited PDF is read in at most one pass (abstract +
  intro + middle + conclusion). Claims buried deep in appendices may be missed
  and classified as `Cannot determine (excerpt only)`.
- **Citation extraction precision**: `.tex` input is most precise (exact
  `\cite{key}` markers). `.docx` injects synthetic markers from field codes.
  `.pdf` input relies on the LLM parsing the rendered reference list —
  author/year/title accuracy depends on PDF text quality and model capability.
- **Unlinked .docx citations**: If Zotero or Mendeley citations were unlinked
  before saving, all field code metadata is gone. The tool warns you and falls
  back to text-only review.
- **Numeric citation styles in .docx**: Styles like `[1]` or `[1,2,3]` are
  fully parsed at the field-code level, but matching `[1]` back to a specific
  claim in a sentence is harder for the LLM. Author-year styles (`Smith 2020`)
  are more reliable for claim attribution.
- **Domain specificity**: The adversarial probes and referee prompts are written
  for astrophysics / astronomy papers. They will still produce useful output for
  other physical sciences, but some probes (e.g. reference frame / alignment)
  are field-specific.

---

## How it works — pipeline

```
manuscript (.tex / .docx / .pdf)  +  refs/*.pdf
        │
        ▼
1. Read manuscript + extract citation metadata
   .tex  → read file + parse companion .bib
   .docx → parse Zotero/Mendeley field codes (CSL JSON)  ← no .bib needed
   .pdf  → extract text only (no citation metadata)
        │
        ▼
2. Build PDF index  →  4-strategy fuzzy matching of bib keys to PDF files
   (exact key · key substring · author+year · title word overlap)
        │
        ▼
3. Extract citation claims from manuscript text
   (LLM extraction or regex fallback)  →  Tier 1 / 2 / 3
        │
        ▼
4. For each Tier 1+2 key (up to --max-citations):
   • Extract text from cited PDF  (smart chunking: head + mid + tail)
   • Ask LLM: does this paper support the claim as stated?
   • Classify: Supported / Partially supported / Not supported / Cannot determine
        │
        ▼
5. Run 10 adversarial probes on the manuscript
        │
        ▼
6. LLM writes Major / Moderate / Minor / Novelty / Stats / Recommendation
   (citation findings escalated into appropriate comment sections)
        │
        ▼
7. Append Citation Audit tables
        │
        ▼
   review/referee_report_local_llm.md
```

---

## Troubleshooting

**`ERROR: Cannot reach LLM server`**
Make sure Ollama is running: `ollama serve`. Then pull a model if you haven't:
`ollama pull llama3.1:8b`.

**`WARNING: No .bib file found`** (.tex input)
The script looked for `*.bib` in the same directory as your `.tex` file. Make
sure your bibliography file is there, or run from the directory containing both.

**`Warning: No Zotero/Mendeley field codes found`** (.docx input)
Citations have been unlinked. In Zotero: *Edit → Preferences → Cite → Word
Processors → Refresh*. Avoid using *Zotero → Unlink Citations* or Word's
*Accept All Changes* before running this tool.

**All citations show `Cannot determine (no PDF)`**
Your PDFs are not matching the bib keys. Rename them as `<BibKey>.pdf` (e.g.
`Smith2020.pdf` where `Smith2020` is the key in your `.bib` or the generated
key shown during the indexing step).

**LLM claim extraction returns nothing**
The model may not be producing valid JSON. Try `--no-llm-extract` to use the
regex fallback, or switch to a model with stronger instruction following
(e.g. `qwen2.5:14b`).

**Report body is very short / generic**
The model's context window is too small to hold the manuscript excerpt and all
the verification results at once. Try a model with a larger context
(`--context-tokens 32768`) or use `--skip-probes` to reduce the prompt size.

**`ERROR: python-docx not installed`**
Run `uv sync` from the project directory (it is included in the default
dependencies) or manually: `pip install python-docx`.

---

## Contributing

Contributions welcome. Some areas where improvements would be valuable:

- Support for additional document formats (Overleaf export, MNRAS/A&A templates)
- DOI-based PDF lookup for papers without arXiv IDs
- Parallel claim verification using `asyncio`
- A `--field` flag to swap the adversarial probe set for other disciplines

---

## License

MIT License. See [LICENSE](LICENSE) for details.
