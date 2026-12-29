"""Unit and governance tests for zero-CU preprint-draft figures and PDF generation from paper/draft.md."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DRAFT_MD_PATH = REPO_ROOT / "paper" / "draft.md"
CSS_PATH = REPO_ROOT / "paper" / "biorxiv.css"
FIGURES_DIR = REPO_ROOT / "paper" / "figures"
OUTPUT_PDF_PATH = REPO_ROOT / "paper" / "draft_biorxiv.pdf"
CU_LEDGER_PATH = REPO_ROOT / "runs" / "cu_ledger.csv"
CU_RESERVATIONS_PATH = REPO_ROOT / "runs" / "cu_reservations.jsonl"
P3_3_SUMMARY_PATH = REPO_ROOT / "runs" / "p3_3_summary.json"
P3_5_PROBING_PATH = REPO_ROOT / "runs" / "p3_5_probing_ci.json"
B1_BASELINE_PATH = REPO_ROOT / "runs" / "p5_b1_eog_baseline.json"
SYNC_SCRIPT_PATH = REPO_ROOT / "scripts" / "p3_5_sync_p3_3.py"
FIGURE_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_biorxiv_figures.py"
BUILD_SCRIPT_PATH = REPO_ROOT / "scripts" / "build_biorxiv_pdf.py"

EXPECTED_SHA256 = {
    DRAFT_MD_PATH: "1ec6bf5b202b578bd2a468633ff0152378f36b14e17bb7745395d79d6a082ac6",
    CU_LEDGER_PATH: "985579dfb27cba0a435c5e0fdf2c43a2230bb66182e1093b5c7a08a690a126ad",
    CU_RESERVATIONS_PATH: "3848d7f27008011f5a500ae731993d861b6c2c2a2cedd070660a9558727fb27c",
    P3_3_SUMMARY_PATH: "28b1f3f6f4c6a501b00c79e702fdfebff3ff5dc032f8b896cff423fa4c9d3c10",
    P3_5_PROBING_PATH: "d6c0bc7b0409ff62114075ce39ff0fc3a774b0366784c8b35d4c1a2bd5c25a3a",
    SYNC_SCRIPT_PATH: "b4a77162a9079b6809d99a8c13cfc56298cf0f549fb514081ecfa1fdb42fbb66",
}

REQUIRED_UNICODE_SYMBOLS = ("±", "²", "¹", "é", "ö", "Š", "Δ", "–", "—", "→", "∈", "−", "©")
OKABE_ITO_MODE_COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")
FORBIDDEN_LUO_PATTERNS = (
    r"luo2021",
    r"Luo\s*\(\s*2021\s*\)",
    r"Luo,\s*2021",
    r"Luo\s+et\s+al\.",
)
FORBIDDEN_REVIEW_LEAK_PATTERNS = (
    r"Biology Club",
    r"pre-registered",
    r"\bP3-2\b",
    r"\bP3-3\b",
    r"\bpc64\b",
    r"cu_ledger",
    r"cu_reservations",
    r"10\.643075",
    r"waiver",
    r"ABORTED",
    r"TIMED_OUT",
    r"0\s*CU",
    r"zero-compute",
    r"Visual Specification",
    r"abolishes uncalibrated",
    r"erases decodable",
)
REQUIRED_MANUSCRIPT_PHRASES = (
    "Cue-Confounded 64-Channel Motor Imagery EEG",
    "All authors read and approved the final manuscript.",
    "CC BY-NC-ND 4.0",
    "MIT License",
    "CC0",
    "CC BY-NC 4.0",
    "S.K. (Sora Kato) gratefully acknowledges Takuya Fujishima and Kota Hariu",
    "friends who share an interest in biology",
    "160 Hz",
    "Left or right ear lobe",
    "4,768",
    "318",
    "@v0.1",
    "Schalk2004Bci2000",
    "pre-specified",
    "0.7507",
    "0.6932",
    "10.13026/C28G6P",
    "78240–78260",
    "### Ethics Statement",
    "### Funding",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_module(module_name: str, script_path: Path):
    if not script_path.is_file():
        raise FileNotFoundError(f"Missing script: {script_path}")
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG header in {png_path}")
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


class TestBiorxivPdfBuild(unittest.TestCase):
    """Verifies governance constraints, review fixes, official-JSON figure rendering, HTML hooks, and zero-CU PDF output."""

    def _assert_protected_files_unchanged(self) -> None:
        for path, expected_digest in EXPECTED_SHA256.items():
            self.assertTrue(path.is_file(), f"Missing protected file: {path}")
            self.assertEqual(
                _sha256(path),
                expected_digest,
                f"SHA-256 mismatch on protected file {path}",
            )

    def test_01_governance_citation_and_review_guards(self) -> None:
        self._assert_protected_files_unchanged()
        self.assertTrue(B1_BASELINE_PATH.is_file(), "Missing B1 baseline JSON artifact")

        draft_text = DRAFT_MD_PATH.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_LUO_PATTERNS:
            self.assertIsNone(
                re.search(pattern, draft_text, flags=re.IGNORECASE),
                f"Forbidden PENDING_USER citation matched pattern: {pattern}",
            )
        for pattern in FORBIDDEN_REVIEW_LEAK_PATTERNS:
            self.assertIsNone(
                re.search(pattern, draft_text, flags=re.IGNORECASE),
                f"Forbidden internal trace or review leak matched pattern: {pattern}",
            )
        for phrase in REQUIRED_MANUSCRIPT_PHRASES:
            self.assertIn(phrase, draft_text, f"Missing required manuscript phrase: {phrase!r}")

        css_text = CSS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("CC0 / Open Preprint Manuscript", css_text)
        self.assertIn("CC BY-NC-ND 4.0", css_text)
        self.assertIn("margin: 0.65in 0.62in 0.65in 0.62in;", css_text)

        ledger_lines = [
            line.strip()
            for line in CU_LEDGER_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        last_cumulative_cu = float(ledger_lines[-1].split(",")[5])
        self.assertAlmostEqual(last_cumulative_cu, 10.643075, places=6)
        self.assertLess(last_cumulative_cu, 14.0)

        reservation_records = [
            json.loads(line)
            for line in CU_RESERVATIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreater(len(reservation_records), 0)

    def test_02_figure_generation_from_official_jsons_zero_cu(self) -> None:
        fig_builder = _load_module("build_biorxiv_figures", FIGURE_SCRIPT_PATH)
        outputs = fig_builder.build_all_figures(
            summary_json=P3_3_SUMMARY_PATH,
            probing_json=P3_5_PROBING_PATH,
            output_dir=FIGURES_DIR,
        )
        fig1_svg = Path(outputs["figure1_svg"])
        fig1_png = Path(outputs["figure1_png"])
        fig2_svg = Path(outputs["figure2_svg"])
        fig2_png = Path(outputs["figure2_png"])

        for asset in (fig1_svg, fig1_png, fig2_svg, fig2_png):
            self.assertTrue(asset.is_file(), f"Missing generated figure asset: {asset}")
            self.assertGreater(asset.stat().st_size, 8_000, f"Figure asset unexpectedly small: {asset}")

        svg1_text = fig1_svg.read_text(encoding="utf-8")
        self.assertIn("<svg", svg1_text)
        self.assertNotIn("Monotonic", svg1_text, "Figure 1D must not claim universal monotonicity (B3)")
        for token in ("Panel A", "Panel B", "Panel C", "Panel D", "0.9176", "uniform", "random", "motor_cortex_keep", "motor_cortex_drop"):
            self.assertIn(token, svg1_text, f"Figure 1 SVG missing expected specification token: {token}")
        for color in OKABE_ITO_MODE_COLORS:
            self.assertIn(color.lower(), svg1_text.lower(), f"Figure 1 SVG missing Okabe-Ito color {color}")

        svg2_text = fig2_svg.read_text(encoding="utf-8")
        self.assertIn("<svg", svg2_text)
        for token in ("Panel A", "Panel B", "Panel C", "0.5007", "0.6563", "0.5906", "0.5337", "+0.0196", "+0.0915"):
            self.assertIn(token, svg2_text, f"Figure 2 SVG missing expected specification token: {token}")
        for color in OKABE_ITO_MODE_COLORS:
            self.assertIn(color.lower(), svg2_text.lower(), f"Figure 2 SVG missing Okabe-Ito color {color}")

        for png_path in (fig1_png, fig2_png):
            w_px, h_px = _read_png_dimensions(png_path)
            self.assertGreaterEqual(w_px, 2322, f"PNG width too low for >=300 DPI full-width print: {w_px}px in {png_path}")
            self.assertGreaterEqual(h_px, 1200, f"PNG height unexpectedly small: {h_px}px in {png_path}")

        self._assert_protected_files_unchanged()

    def test_03_html_rendering_order_links_lang_and_typography(self) -> None:
        self.assertTrue(CSS_PATH.is_file(), f"Missing stylesheet: {CSS_PATH}")
        builder = _load_module("build_biorxiv_pdf", BUILD_SCRIPT_PATH)
        html_doc = builder.render_biorxiv_html(DRAFT_MD_PATH, CSS_PATH, figures_dir=FIGURES_DIR)

        # Verify explicit lang="en" on root <html>
        self.assertIsNotNone(
            re.search(r'<html\b[^>]*\blang="en"', html_doc),
            "Root <html> element must specify lang='en'",
        )

        # Verify clickable <a href="https://..."> hyperlinks across ORCIDs, DOIs, and References
        for expected_href in (
            'href="https://orcid.org/0009-0006-7824-3266"',
            'href="https://orcid.org/0000-0001-5975-2002"',
            'href="https://doi.org/10.18112/openneuro.ds004362.v1.0.1"',
            'href="https://doi.org/10.13026/C28G6P"',
            'href="https://github.com/facebookresearch/universal-brain"',
            'href="https://arxiv.org/abs/2305.10351"',
        ):
            self.assertIn(expected_href, html_doc, f"Missing clickable hyperlink {expected_href}")

        # Monotonic visual ordering: Tables 1..6 & Figures 1..2 in Results, then References, then Supp Tables S1..S4
        anchors = [
            "<strong>Table 1.</strong>",
            "<strong>Table 2.</strong>",
            "<strong>Figure 1.</strong>",
            "<strong>Table 3.</strong>",
            "<strong>Figure 2.</strong>",
            "<strong>Table 4.</strong>",
            "<strong>Table 5.</strong>",
            "<strong>Table 6.</strong>",
            ">References</h2>",
            "<strong>Table S1.</strong>",
            "<strong>Table S2.</strong>",
            "<strong>Table S3.</strong>",
            "<strong>Table S4.</strong>",
        ]
        positions = []
        for anchor in anchors:
            idx = html_doc.find(anchor)
            self.assertGreater(idx, -1, f"Missing expected anchor in HTML: {anchor}")
            positions.append(idx)
        self.assertEqual(
            positions,
            sorted(positions),
            f"Visual anchors are out of monotonic order: {list(zip(anchors, positions))}",
        )

        # 10 tables (Tables 1-6 + S1-S4) + 2 figure containers with embedded artwork
        self.assertEqual(len(re.findall(r"<table\b", html_doc)), 10)
        self.assertEqual(len(re.findall(r"<thead\b", html_doc)), 10)
        self.assertEqual(len(re.findall(r'<figure class="biorxiv-figure-spec"', html_doc)), 2)
        self.assertEqual(len(re.findall(r'class="figure-asset-wrap"', html_doc)), 2)
        self.assertNotIn('class="figure-placeholder-status"', html_doc)

        with tempfile.TemporaryDirectory(prefix="agy_empty_figs_") as empty_dir:
            fallback_html = builder.render_biorxiv_html(
                DRAFT_MD_PATH,
                CSS_PATH,
                figures_dir=Path(empty_dir),
            )
            self.assertEqual(len(re.findall(r'class="figure-placeholder-status"', fallback_html)), 2)

        # MathML rendered cleanly with zero raw $...$
        self.assertGreaterEqual(len(re.findall(r"<math\b", html_doc)), 2)
        self.assertIn("<msub>", html_doc)
        self.assertNotIn(r"$\mu", html_doc)

        for symbol in REQUIRED_UNICODE_SYMBOLS:
            self.assertIn(symbol, html_doc, f"Missing required Unicode symbol in HTML: {symbol!r}")

        self.assertIn('class="manuscript-two-col"', html_doc)
        self.assertIn("column-span: all;", html_doc)
        self.assertIn("Charter", html_doc)
        self.assertIn("Courier", html_doc)
        self.assertIn('"STIX Two Math"', html_doc)
        self.assertIn('class="preprint-notice"', html_doc)
        self.assertIn('class="references-list"', html_doc)
        self.assertIn('class="supplementary-section"', html_doc)

        for pattern in FORBIDDEN_LUO_PATTERNS:
            self.assertIsNone(re.search(pattern, html_doc, flags=re.IGNORECASE))

    def test_04_build_pdf_and_verify_fonts_and_immutability_zero_cu(self) -> None:
        builder = _load_module("build_biorxiv_pdf", BUILD_SCRIPT_PATH)
        result = builder.build_biorxiv_pdf(
            input_md=DRAFT_MD_PATH,
            css_path=CSS_PATH,
            output_pdf=OUTPUT_PDF_PATH,
            figures_dir=FIGURES_DIR,
        )
        self.assertTrue(OUTPUT_PDF_PATH.is_file(), "Output PDF was not created")
        pdf_bytes = OUTPUT_PDF_PATH.read_bytes()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1."), "Invalid PDF magic header")
        self.assertGreater(len(pdf_bytes), 50_000, "PDF size unexpectedly small")
        self.assertGreaterEqual(result["page_count"], 11, "Unexpectedly low PDF page count")

        # Verify clickable /URI annotations exist in generated PDF
        self.assertGreaterEqual(
            len(re.findall(rb"/URI\s*\(", pdf_bytes)),
            14,
            "Expected clickable /URI link annotations in generated PDF",
        )

        embedded_fonts = {
            f.decode("latin1")
            for f in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", pdf_bytes)
        }
        joined_fonts = " ".join(sorted(embedded_fonts))
        self.assertIn("Charter", joined_fonts, f"Expected Charter body font in PDF: {embedded_fonts}")
        self.assertIn("Courier", joined_fonts, f"Expected Courier code font in PDF: {embedded_fonts}")
        self.assertNotIn(
            "TimesNewRomanPS-ItalicMT",
            joined_fonts,
            "Overhanging TimesNewRomanPS-ItalicMT must not be embedded",
        )

        pos = 0
        while True:
            s = pdf_bytes.find(b"stream", pos)
            if s == -1:
                break
            nl = pdf_bytes.find(b"\n", s)
            if pdf_bytes[s:nl].strip() != b"stream":
                pos = s + 6
                continue
            e = pdf_bytes.find(b"endstream", nl + 1)
            if e == -1:
                break
            raw = pdf_bytes[nl + 1 : e].strip(b"\r\n")
            try:
                dec = zlib.decompress(raw)
                if b"begincmap" in dec and b"<00> <FF>" in dec and b"D835" in dec:
                    self.fail("Found unnamed 1-byte Type3 math CMap instead of vector STIX Two Math")
            except Exception:
                pass
            pos = e + 9

        self._assert_protected_files_unchanged()


if __name__ == "__main__":
    unittest.main()
