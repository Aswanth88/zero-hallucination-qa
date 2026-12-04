"""
Generates test_data/sample_document.pdf — a 2-page PDF used for demonstrating
PDF ingestion + page-level citation.

Why the `_safe()` helper?
    fpdf2's built-in Helvetica font only supports Latin-1. Characters such as
    the em dash (—), curly quotes (' ' " "), en dash (–), ellipsis (…), and
    non-breaking space all raise FPDFUnicodeEncodingException. We transliterate
    them to ASCII equivalents before writing, so the PDF stays readable without
    bundling a Unicode font file.

Run:
    python test_data/make_test_pdf.py
"""
from pathlib import Path
from fpdf import FPDF


_UNICODE_TO_ASCII = {
    "\u2014": "-",   # em dash
    "\u2013": "-",   # en dash
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u201C": '"',   # left double quote
    "\u201D": '"',   # right double quote
    "\u2026": "...", # ellipsis
    "\u00A0": " ",   # non-breaking space
    "\u2022": "*",   # bullet
    "\u20B9": "INR", # rupee symbol
}


def _safe(text: str) -> str:
    """Transliterate common Unicode punctuation, then strip anything non-Latin-1."""
    for src, dst in _UNICODE_TO_ASCII.items():
        text = text.replace(src, dst)
    # Final safety net: drop anything still outside Latin-1.
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build():
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ---------- Page 1 ----------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _safe("Project Nimbus - Internal Brief"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", size=11)

    page1_paragraphs = [
        "Project Nimbus is a joint data-platform initiative sponsored by the "
        "Platform Engineering organisation. The kickoff date is scheduled for "
        "14 April 2026 and the target general-availability date is 30 September 2026.",

        "The project is led by Priya Raghavan, Director of Platform Engineering, "
        "with Sanjay Mehta acting as technical lead. The steering committee "
        "consists of the CTO, the VP of Engineering, and the Head of Data "
        "Governance.",

        "Initial scope covers three capabilities: a unified event bus, a "
        "self-service analytics layer, and a metadata catalogue. Features outside "
        "these three areas are explicitly out of scope for phase one.",

        "The engineering budget is 4.2 crore INR for the fiscal year, with a "
        "contingency reserve of 10 percent held by the finance team.",
    ]
    for p in page1_paragraphs:
        pdf.multi_cell(0, 6, _safe(p))
        pdf.ln(2)

    # ---------- Page 2 ----------
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, _safe("Risks and Open Questions"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", size=11)

    page2_paragraphs = [
        "Top risk (R-01): dependency on the legacy billing system team, whose "
        "roadmap may slip by two quarters. Mitigation is to freeze the interface "
        "contract by 30 January 2026.",

        "Risk (R-02): data-privacy review for cross-region replication is not yet "
        "scheduled. The Data Governance head must approve the design before the "
        "end of Q1 2026.",

        "Open question Q-01: should the metadata catalogue be managed by Nimbus "
        "or by the existing Datahub cluster? Decision owner: Sanjay Mehta; due "
        "date: 15 March 2026.",

        "This brief intentionally does not cover the marketing launch plan, the "
        "customer-facing pricing strategy, or the office relocation schedule.",
    ]
    for p in page2_paragraphs:
        pdf.multi_cell(0, 6, _safe(p))
        pdf.ln(2)

    out = Path(__file__).resolve().parent / "sample_document.pdf"
    pdf.output(str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    build()