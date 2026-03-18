#!/usr/bin/env python3
"""
app.py — Browser UI for local-peer-review.

Launch:
    uv run app.py
    # or, with the venv active:
    python app.py

Opens http://localhost:7860 in your default browser automatically.
"""

import os
import re
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

import gradio as gr

# ── Import the pipeline from sibling module ───────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from local_peer_review import (
    BibEntry, CitationClaim, VerificationResult,
    extract_full_pdf_text, extract_pdf_text, extract_tex_text,
    extract_docx_data, find_references_section, parse_refs_with_llm,
    parse_bib_file, build_pdf_index,
    extract_claims_llm, extract_claims_regex,
    verify_claim, run_probes, generate_report_body, build_citation_audit,
    llm, parse_json_from_response,
)
from openai import OpenAI


# ─────────────────────────────────────────────────────────────────────────────
# Provider presets
# ─────────────────────────────────────────────────────────────────────────────

PROVIDERS: dict[str, dict] = {
    "Ollama (local — no API key)": {
        "base_url": "http://localhost:11434/v1",
        "api_key":  "ollama",
        "models":   ["llama3.1:8b", "llama3.1:70b", "mistral:7b", "qwen2.5:14b"],
        "context":  8192,
        "key_hint": "Leave as 'ollama'",
    },
    "LM Studio (local — no API key)": {
        "base_url": "http://localhost:1234/v1",
        "api_key":  "lm-studio",
        "models":   ["local-model"],
        "context":  8192,
        "key_hint": "Leave as 'lm-studio'",
    },
    "Groq (free cloud)": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key":  "",
        "models":   ["llama-3.3-70b-versatile", "llama-3.1-8b-instant",
                     "mixtral-8x7b-32768"],
        "context":  131072,
        "key_hint": "gsk_... — free at console.groq.com",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "api_key":  "",
        "models":   ["gpt-4o-mini", "gpt-4o"],
        "context":  128000,
        "key_hint": "sk-...",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key":  "",
        "models":   [
            "meta-llama/llama-3.1-8b-instruct:free",
            "meta-llama/llama-3.3-70b-instruct",
            "anthropic/claude-3.5-sonnet",
            "google/gemini-2.0-flash-001",
        ],
        "context":  131072,
        "key_hint": "sk-or-... — openrouter.ai",
    },
    "Together AI": {
        "base_url": "https://api.together.xyz/v1",
        "api_key":  "",
        "models":   ["meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                     "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"],
        "context":  131072,
        "key_hint": "together_... — together.ai",
    },
    "Custom": {
        "base_url": "",
        "api_key":  "",
        "models":   [],
        "context":  8192,
        "key_hint": "Enter your API key",
    },
}

DEFAULT_PROVIDER = "Ollama (local — no API key)"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _file_path(f) -> str | None:
    """Extract the real filesystem path from a Gradio file object (any version)."""
    if f is None:
        return None
    # Gradio 4–6: objects have .path or .name
    for attr in ("path", "name"):
        v = getattr(f, attr, None)
        if v:
            return str(v)
    if isinstance(f, dict):
        return str(f.get("path", f.get("name", ""))) or None
    return str(f) if f else None


def _setup_pdf_folder(
    uploaded_pdfs,
    folder_path_str: str,
) -> tuple[str, str | None]:
    """
    Return (pdf_folder_path, temp_dir_to_cleanup | None).
    Prefers typed folder path; falls back to uploaded files copied to a temp dir.
    """
    if folder_path_str and folder_path_str.strip():
        folder = Path(folder_path_str.strip())
        if not folder.exists():
            raise FileNotFoundError(f"PDF folder not found: {folder_path_str}")
        return str(folder), None

    if not uploaded_pdfs:
        raise ValueError(
            "No PDFs provided — upload PDF files or enter a local folder path."
        )

    tmp = tempfile.mkdtemp(prefix="lpr_pdfs_")
    for f in uploaded_pdfs:
        src = _file_path(f)
        if src and Path(src).exists():
            shutil.copy2(src, Path(tmp) / Path(src).name)
    return tmp, tmp


def _strip_markup(msg: str) -> str:
    """Remove Rich/Markdown markup tags for plain log output."""
    return re.sub(r"\[/?[a-zA-Z_ ]+\]", "", str(msg))


# ─────────────────────────────────────────────────────────────────────────────
# Gradio event: update fields when provider changes
# ─────────────────────────────────────────────────────────────────────────────

def on_provider_change(provider_name: str):
    p      = PROVIDERS.get(provider_name, PROVIDERS["Custom"])
    models = p["models"]
    return (
        gr.update(value=p["base_url"]),
        gr.update(placeholder=p["key_hint"],
                  value=p["api_key"] if p["api_key"] else ""),
        gr.update(choices=models, value=models[0] if models else ""),
        gr.update(value=p["context"]),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Core streaming pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_review(
    manuscript_file,
    bib_file,
    uploaded_pdfs,
    pdf_folder_path: str,
    provider_name: str,
    base_url: str,
    api_key: str,
    model: str,
    context_tokens: int,
    max_citations: int,
    skip_probes: bool,
    no_llm_extract: bool,
):
    """
    Generator: yields (log_str, report_markdown, download_file_path) tuples.
    Each yield updates the three output components in the browser in real time.
    """
    log_lines: list[str] = []
    tmp_to_cleanup: str | None = None

    def log(msg: str = "") -> str:
        log_lines.append(_strip_markup(msg))
        return "\n".join(log_lines)

    def emit(msg: str = "", report: str = "", dl: str | None = None):
        """Yield the three output values after appending msg to the log."""
        return log(msg), report, dl

    try:
        # ── Validate mandatory inputs ─────────────────────────────────────────
        mpath_raw = _file_path(manuscript_file)
        if not mpath_raw:
            yield emit("❌  Please upload a manuscript (.tex / .pdf / .docx).")
            return

        manuscript_path = Path(mpath_raw)
        suffix = manuscript_path.suffix.lower()
        if suffix not in (".tex", ".pdf", ".docx"):
            yield emit(f"❌  Unsupported format: {suffix!r}. Use .tex, .pdf, or .docx.")
            return

        model   = model.strip()
        api_key = api_key.strip() or "ollama"
        base_url = base_url.strip()
        context_tokens = int(context_tokens)

        # ── Connect to LLM ────────────────────────────────────────────────────
        yield emit(f"Connecting to {provider_name}  [{model}] ...")
        client = OpenAI(base_url=base_url, api_key=api_key)
        test   = llm(client, model, "You are a helpful assistant.",
                     "Reply with exactly one word: OK", max_tokens=8)
        if "LLM_ERROR" in test:
            msg = (
                f"❌  Cannot reach LLM.\n\n{test}\n\n"
                "Check:\n"
                "  • Ollama: is `ollama serve` running?\n"
                "  • Groq / OpenAI / OpenRouter: is your API key correct?\n"
                "  • Custom: is the base URL reachable from this machine?"
            )
            yield emit(msg)
            return
        yield emit(f"✓  LLM connected  (response: {test[:40].strip()!r})")

        # ── Set up PDF folder ─────────────────────────────────────────────────
        try:
            pdf_folder, tmp_to_cleanup = _setup_pdf_folder(
                uploaded_pdfs, pdf_folder_path
            )
        except (FileNotFoundError, ValueError) as e:
            yield emit(f"❌  {e}")
            return

        # ── Read manuscript ───────────────────────────────────────────────────
        bib_entries: dict[str, BibEntry] = {}
        yield emit(f"\nReading manuscript: {manuscript_path.name}  ({suffix})")

        if suffix == ".tex":
            manuscript_text = extract_tex_text(str(manuscript_path))

            # Resolve .bib: uploaded file first, then sibling in same dir
            bib_raw = _file_path(bib_file)
            if bib_raw and Path(bib_raw).exists():
                bib_path = bib_raw
            else:
                sibling = list(manuscript_path.parent.glob("*.bib"))
                bib_path = str(sibling[0]) if sibling else None

            if bib_path:
                bib_entries = parse_bib_file(bib_path)
                yield emit(f"  ✓  {len(bib_entries)} bibliography entries  "
                           f"({Path(bib_path).name})")
            else:
                yield emit("  ⚠  No .bib file found — please upload it alongside "
                           "the .tex for citation verification.")

        elif suffix == ".pdf":
            yield emit("  Extracting all pages (no character limit)...")
            full_text, ok = extract_full_pdf_text(str(manuscript_path))
            if not ok:
                yield emit("❌  Could not extract text — the PDF may be scanned "
                           "(image-only). Try providing the .tex source instead.")
                return
            yield emit(f"  Full text: {len(full_text):,} chars")

            # Capped excerpt for LLM prompts (keeps context manageable)
            manuscript_text = extract_pdf_text(str(manuscript_path),
                                               max_chars=12000)[0]

            yield emit("  Locating references section...")
            refs_section = find_references_section(full_text)
            if refs_section:
                yield emit(f"  References section: {len(refs_section):,} chars — "
                           "parsing with LLM...")
                bib_entries = parse_refs_with_llm(
                    client, model, refs_section, context_tokens
                )
                if bib_entries:
                    preview = ", ".join(list(bib_entries)[:5])
                    suffix2 = f" ..." if len(bib_entries) > 5 else ""
                    yield emit(f"  ✓  {len(bib_entries)} references parsed  "
                               f"({preview}{suffix2})")
                else:
                    yield emit("  ⚠  Reference parsing returned no results. "
                               "Try a stronger model or provide a .tex source.")
            else:
                yield emit("  ⚠  No references section found in PDF. "
                           "Citation verification will be skipped.")

        elif suffix == ".docx":
            manuscript_text, bib_entries = extract_docx_data(str(manuscript_path))
            if bib_entries:
                preview = ", ".join(list(bib_entries)[:5])
                suffix2 = " ..." if len(bib_entries) > 5 else ""
                yield emit(f"  ✓  {len(bib_entries)} cited papers from "
                           f"Zotero/Mendeley field codes  ({preview}{suffix2})")
            else:
                yield emit("  ⚠  No Zotero/Mendeley field codes found. "
                           "Were citations unlinked before saving?")

        yield emit(f"  Manuscript excerpt for LLM: "
                   f"{len(manuscript_text):,} chars")

        # ── Build PDF index ───────────────────────────────────────────────────
        yield emit(f"\nIndexing cited PDFs in:  {pdf_folder}")
        matched, unmatched_keys, _ = build_pdf_index(pdf_folder, bib_entries)
        n_total = len(list(Path(pdf_folder).glob("**/*.pdf")))
        yield emit(f"  PDFs found: {n_total}  │  "
                   f"Matched: {len(matched)}  │  "
                   f"Unmatched keys: {len(unmatched_keys)}")
        if unmatched_keys[:6]:
            preview_u = ", ".join(unmatched_keys[:6])
            dots = " ..." if len(unmatched_keys) > 6 else ""
            yield emit(f"  Unmatched: {preview_u}{dots}")

        # ── Extract citation claims ───────────────────────────────────────────
        yield emit("\nExtracting citation claims from manuscript...")
        claims: list[CitationClaim] = []

        if bib_entries:
            if no_llm_extract:
                claims = extract_claims_regex(manuscript_text,
                                              list(bib_entries.keys()))
            else:
                chars_per_chunk = max(3000, (context_tokens // 4) * 4)
                all_claims: list[CitationClaim] = []
                for i in range(0, len(manuscript_text), chars_per_chunk):
                    chunk = manuscript_text[i: i + chars_per_chunk]
                    all_claims.extend(
                        extract_claims_llm(client, model, chunk,
                                           list(bib_entries.keys()))
                    )
                seen: set[tuple] = set()
                for c in all_claims:
                    uid = (c.key, c.claim_summary[:50])
                    if uid not in seen and c.key in bib_entries:
                        seen.add(uid)
                        claims.append(c)
                if not claims:
                    claims = extract_claims_regex(manuscript_text,
                                                  list(bib_entries.keys()))

        t1 = sum(1 for c in claims if c.tier == 1)
        yield emit(f"  {len(claims)} claims found  ({t1} Tier 1 quantitative)")

        # Prioritise (Tier 1 first) and cap at max_citations unique keys
        claims.sort(key=lambda c: c.tier)
        key_count:   dict[str, int]  = {}
        unique_keys: list[str]       = []
        final_claims: list[CitationClaim] = []
        for c in claims:
            if c.key not in matched:
                continue
            if key_count.get(c.key, 0) >= 3:
                continue
            if c.key not in unique_keys:
                if len(unique_keys) >= max_citations:
                    break
                unique_keys.append(c.key)
            final_claims.append(c)
            key_count[c.key] = key_count.get(c.key, 0) + 1

        yield emit(f"  Will verify {len(final_claims)} claims "
                   f"across {len(unique_keys)} unique papers")

        # ── Read cited PDFs ───────────────────────────────────────────────────
        pdf_texts:       dict[str, str] = {}
        unreadable_keys: list[str]      = []
        chars_per_pdf = min(8000, (context_tokens // 3) * 4)

        if unique_keys:
            yield emit(f"\nReading {len(unique_keys)} cited PDFs "
                       f"(up to {chars_per_pdf:,} chars each)...")
            for key in unique_keys:
                text, ok = extract_pdf_text(matched[key], max_chars=chars_per_pdf)
                if ok and text.strip():
                    pdf_texts[key] = text
                else:
                    unreadable_keys.append(key)
            yield emit(f"  Readable: {len(pdf_texts)}  │  "
                       f"Unreadable (scanned): {len(unreadable_keys)}")

        # ── Verify citation claims ────────────────────────────────────────────
        verification_results: list[VerificationResult] = []
        if final_claims:
            yield emit(f"\nVerifying {len(final_claims)} citation claims...")
            icons = {"Supported": "✓", "Partially supported": "~",
                     "Not supported": "✗"}
            for i, claim in enumerate(final_claims, 1):
                if claim.key in unreadable_keys:
                    r = VerificationResult(
                        key=claim.key,
                        claim_summary=claim.claim_summary,
                        verdict="Cannot determine (unreadable PDF)",
                        evidence="",
                        pdf_path=matched.get(claim.key),
                    )
                elif claim.key not in pdf_texts:
                    r = VerificationResult(
                        key=claim.key,
                        claim_summary=claim.claim_summary,
                        verdict="Cannot determine (no PDF)",
                        evidence="",
                    )
                else:
                    r = verify_claim(client, model, claim,
                                     pdf_texts[claim.key], chars_per_pdf)
                    r.pdf_path = matched.get(claim.key)

                icon = icons.get(r.verdict, "?")
                yield emit(f"  [{i:>2}/{len(final_claims)}] {icon}  "
                           f"{claim.key}  —  {r.verdict}")
                verification_results.append(r)

        # ── Adversarial probes ────────────────────────────────────────────────
        probe_results: dict[str, str] = {}
        if not skip_probes:
            yield emit("\nRunning 10 adversarial probes...")
            probe_results = run_probes(client, model, manuscript_text)
            n_concerns = sum(1 for v in probe_results.values()
                             if "CONCERN" in str(v).upper())
            yield emit(f"  {n_concerns}/10 probes raised concerns")

        # ── Generate referee report ───────────────────────────────────────────
        yield emit("\nGenerating referee report  (30–90 s) ...")

        title = "Unknown"
        m = re.search(r"\\title\{([^}]+)\}", manuscript_text)
        if m:
            title = m.group(1).replace("\\\\", " ").replace("\n", " ").strip()
        else:
            for line in manuscript_text.splitlines():
                line = line.strip()
                if line and not line.startswith("\\"):
                    title = line[:120]
                    break

        report_body = generate_report_body(
            client, model, manuscript_text, title,
            verification_results, probe_results,
        )
        citation_audit = build_citation_audit(
            verification_results, unmatched_keys, unreadable_keys,
            len(matched), len(bib_entries),
        )

        probe_section = ""
        if probe_results and "raw" not in probe_results:
            probe_section = "\n---\n\n## Adversarial Probe Results\n"
            for k, v in probe_results.items():
                probe_section += f"\n**Probe {k}**: {v}"

        header = (
            f"# Simulated Referee Report\n"
            f"**Paper**: {title}  \n"
            f"**Date**: {date.today().isoformat()}  \n"
            f"**Manuscript**: {manuscript_path.name}  \n"
            f"**Model**: {model} @ {base_url}  \n"
            f"**PDFs matched**: {len(matched)} / {len(bib_entries)} keys  \n\n"
            "---\n\n"
        )
        full_report = header + report_body + probe_section + "\n\n" + citation_audit

        # ── Save report to temp file for download ─────────────────────────────
        tmp_report = tempfile.NamedTemporaryFile(
            suffix=".md", prefix="referee_report_",
            delete=False, mode="w", encoding="utf-8",
        )
        tmp_report.write(full_report)
        tmp_report.close()

        # ── Final summary in log ──────────────────────────────────────────────
        n_s  = sum(1 for r in verification_results if r.verdict == "Supported")
        n_p  = sum(1 for r in verification_results if r.verdict == "Partially supported")
        n_ns = sum(1 for r in verification_results if r.verdict == "Not supported")
        n_cd = sum(1 for r in verification_results if "Cannot" in r.verdict)
        probe_line = ""
        if probe_results:
            nc = sum(1 for v in probe_results.values()
                     if "CONCERN" in str(v).upper())
            probe_line = f"Probes:  {nc}/10 concerns\n"

        summary = (
            f"\n{'─'*50}\n"
            f"✅  REVIEW COMPLETE\n"
            f"{'─'*50}\n"
            f"Citations verified:  {len(verification_results)}\n"
            f"  ✓ Supported:           {n_s}\n"
            f"  ~ Partially supported: {n_p}\n"
            f"  ✗ Not supported:       {n_ns}\n"
            f"  ? Cannot determine:    {n_cd}\n"
            f"{probe_line}"
            f"\nReport saved — use the Download button below.\n"
        )
        yield log(summary), full_report, tmp_report.name

    except Exception:
        import traceback
        yield emit(f"❌  Unexpected error:\n\n```\n{traceback.format_exc()}\n```")

    finally:
        if tmp_to_cleanup:
            shutil.rmtree(tmp_to_cleanup, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# Build the Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
/* wider container */
.gradio-container { max-width: 1400px !important; }
/* monospace log box */
#log-box textarea { font-family: "JetBrains Mono", "Fira Code", monospace;
                    font-size: 0.82rem; }
/* report panel scrollable */
#report-box { max-height: 72vh; overflow-y: auto;
              border: 1px solid #e0e0e0; border-radius: 8px;
              padding: 1.2rem 1.6rem; }
footer { display: none !important; }
"""

_p0 = PROVIDERS[DEFAULT_PROVIDER]

with gr.Blocks(title="local-peer-review") as demo:

    # ── Header ────────────────────────────────────────────────────────────────
    gr.Markdown(
        "# 📄 local-peer-review\n"
        "Upload your manuscript and cited PDFs, choose a model, and get a "
        "full referee report with citation verification — entirely on your machine."
    )

    with gr.Row(equal_height=False):

        # ── LEFT PANEL: inputs ────────────────────────────────────────────────
        with gr.Column(scale=4, min_width=340):

            gr.Markdown("### 1 · Manuscript")
            manuscript_file = gr.File(
                label="Manuscript  (.tex / .pdf / .docx)",
                file_types=[".tex", ".pdf", ".docx"],
                file_count="single",
            )
            bib_file = gr.File(
                label=".bib file  (required for .tex; ignored otherwise)",
                file_types=[".bib"],
                file_count="single",
            )

            gr.Markdown("### 2 · Cited paper PDFs")
            with gr.Tabs():
                with gr.Tab("📁  Local folder"):
                    pdf_folder_path = gr.Textbox(
                        label="Folder path",
                        placeholder="/home/you/papers/refs/",
                        info="All PDFs inside (including sub-folders) are indexed.",
                    )
                with gr.Tab("⬆  Upload PDFs"):
                    uploaded_pdfs = gr.File(
                        label="Select cited-paper PDFs",
                        file_count="multiple",
                        file_types=[".pdf"],
                    )

            gr.Markdown("### 3 · LLM")
            provider_dd = gr.Dropdown(
                choices=list(PROVIDERS),
                value=DEFAULT_PROVIDER,
                label="Provider",
            )
            base_url_tb = gr.Textbox(
                value=_p0["base_url"],
                label="API base URL",
            )
            api_key_tb = gr.Textbox(
                value=_p0["api_key"],
                placeholder=_p0["key_hint"],
                label="API key",
                type="password",
                info="Never stored — used only for this session.",
            )
            model_dd = gr.Dropdown(
                choices=_p0["models"],
                value=_p0["models"][0],
                label="Model",
                allow_custom_value=True,
                info="Type any model name not shown in the list.",
            )
            context_dd = gr.Dropdown(
                choices=[4096, 8192, 16384, 32768, 128000, 131072],
                value=_p0["context"],
                label="Context window  (tokens)",
                info="Match this to your model's actual context size.",
            )

            with gr.Accordion("⚙  Advanced options", open=False):
                max_cit_sl = gr.Slider(
                    minimum=1, maximum=30, value=15, step=1,
                    label="Max citation keys to verify",
                    info="Tier 1 (quantitative claims) are verified first.",
                )
                skip_probes_cb = gr.Checkbox(
                    label="Skip adversarial probes  (faster)",
                    info="Omits the 10 standard referee checks.",
                )
                no_llm_extract_cb = gr.Checkbox(
                    label="Use regex citation extraction  (saves tokens)",
                    info="Faster but less accurate than LLM-based extraction.",
                )

            run_btn = gr.Button("🔍  Run Review", variant="primary", size="lg")

        # ── RIGHT PANEL: output ───────────────────────────────────────────────
        with gr.Column(scale=6, min_width=500):

            gr.Markdown("### Progress")
            log_box = gr.Textbox(
                label="",
                elem_id="log-box",
                lines=10,
                max_lines=22,
                autoscroll=True,
                interactive=False,
                placeholder="Progress will appear here after clicking Run Review …",
            )

            gr.Markdown("### Referee Report")
            report_box = gr.Markdown(
                value="",
                elem_id="report-box",
            )

            download_btn = gr.File(
                label="⬇  Download report  (.md)",
                visible=False,
                interactive=False,
            )

    # ── Wire up events ────────────────────────────────────────────────────────

    # Auto-fill LLM settings when provider changes
    provider_dd.change(
        fn=on_provider_change,
        inputs=[provider_dd],
        outputs=[base_url_tb, api_key_tb, model_dd, context_dd],
    )

    # Run the review (streaming generator)
    run_btn.click(
        fn=run_review,
        inputs=[
            manuscript_file, bib_file,
            uploaded_pdfs, pdf_folder_path,
            provider_dd, base_url_tb, api_key_tb, model_dd, context_dd,
            max_cit_sl, skip_probes_cb, no_llm_extract_cb,
        ],
        outputs=[log_box, report_box, download_btn],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Entry point for `uv run local-peer-review-ui`."""
    demo.queue()
    demo.launch(
        inbrowser=True,
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        css=CSS,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch(
        inbrowser=True,          # opens browser automatically
        server_name="0.0.0.0",   # also reachable from other machines on the LAN
        server_port=7860,
        show_error=True,
        css=CSS,
        theme=gr.themes.Soft(),
    )
