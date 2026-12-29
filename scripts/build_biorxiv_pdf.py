#!/usr/bin/env python3
"""Zero-CU offline preprint-draft PDF builder for paper/draft.md.

Pipeline:
1. Verify read-only SHA-256 integrity of protected governance and manuscript files.
2. Convert paper/draft.md -> standalone HTML5 (lang="en", autolink_bare_uris, native MathML) via local Pandoc.
3. Apply deterministic structural hooks (title/author/preprint-draft notice, abstract box,
   table caption/note grouping for Tables 1-6 & Supplementary Tables S1-S4, structured <wbr>
   break points in long code tokens, automatic Figure 1 & Figure 2 SVG/PNG embedding,
   two-column prose wrapping, hanging-indent references, and full-width supplementary tables)
   without modifying any source manuscript text.
4. Render tagged US Letter PDF via local headless Google Chrome (--disable-gpu, 0 CU).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_MD = REPO_ROOT / "paper" / "draft.md"
DEFAULT_CSS_PATH = REPO_ROOT / "paper" / "biorxiv.css"
DEFAULT_FIGURES_DIR = REPO_ROOT / "paper" / "figures"
DEFAULT_OUTPUT_PDF = REPO_ROOT / "paper" / "draft_biorxiv.pdf"

PANDOC_CANDIDATES = (
    "/opt/homebrew/bin/pandoc",
    "/usr/local/bin/pandoc",
    shutil.which("pandoc") or "",
)
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
)

PROTECTED_SHA256: Dict[Path, str] = {
    REPO_ROOT / "paper" / "draft.md": "1ec6bf5b202b578bd2a468633ff0152378f36b14e17bb7745395d79d6a082ac6",
    REPO_ROOT / "runs" / "cu_ledger.csv": "985579dfb27cba0a435c5e0fdf2c43a2230bb66182e1093b5c7a08a690a126ad",
    REPO_ROOT / "runs" / "cu_reservations.jsonl": "3848d7f27008011f5a500ae731993d861b6c2c2a2cedd070660a9558727fb27c",
}


def compute_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_protected_files() -> None:
    """Fail fast if any protected manuscript or CU governance file differs from its locked hash."""
    for path, expected_sha in PROTECTED_SHA256.items():
        if not path.is_file():
            raise FileNotFoundError(f"Protected file missing: {path}")
        observed_sha = compute_sha256(path)
        if observed_sha != expected_sha:
            raise RuntimeError(
                f"Immutable file hash mismatch for {path}: expected {expected_sha}, got {observed_sha}"
            )


def _resolve_binary(candidates: tuple[str, ...], label: str) -> str:
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(f"Required local binary not found for {label}: checked {candidates}")


def _find_figure_asset(fig_id: str, figures_dir: Optional[Path]) -> Optional[Path]:
    """Locate rendered vector/raster figure artwork for Figure `fig_id` (preferring vector SVG)."""
    if figures_dir is None or not figures_dir.is_dir():
        return None
    candidate_names = (
        f"figure{fig_id}.svg",
        f"fig{fig_id}.svg",
        f"figure_{fig_id}.svg",
        f"figure{fig_id}.png",
        f"fig{fig_id}.png",
        f"figure_{fig_id}.png",
    )
    for name in candidate_names:
        candidate = figures_dir / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _encode_figure_data_uri(asset_path: Path) -> str:
    """Encode local SVG or PNG figure asset as a self-contained data URI for offline headless rendering."""
    raw = asset_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    if asset_path.suffix.lower() == ".svg":
        mime = "image/svg+xml"
    else:
        mime = mimetypes.guess_type(str(asset_path))[0] or "image/png"
    return f"data:{mime};base64,{b64}"


def _inject_code_wbr(html_doc: str) -> str:
    """Insert zero-character <wbr> break points in long snake_case/path and multi-part <code> tokens."""

    def _transform_code(code_match: re.Match[str]) -> str:
        inner = code_match.group(1)
        if "__" in inner:
            segments = inner.split("__")
            wrapped_segments = [
                re.sub(r"_", "_<wbr>", seg) if (len(seg) >= 16 and "_" in seg) else seg
                for seg in segments
            ]
            return f"<code>{'__<wbr>'.join(wrapped_segments)}</code>"
        if len(inner) >= 14 and ("_" in inner or "/" in inner or "::" in inner):
            inner = re.sub(r"(::|_|/)", r"\1<wbr>", inner)
            return f"<code>{inner}</code>"
        if len(inner) >= 16 and (" (" in inner or " [" in inner or "; " in inner):
            inner = inner.replace("; ", "; <wbr>")
            inner = inner.replace(" (", " <wbr>(")
            inner = inner.replace(" [", " <wbr>[")
        return f"<code>{inner}</code>"

    return re.sub(r"<code>(.*?)</code>", _transform_code, html_doc, flags=re.DOTALL)


def _postprocess_pandoc_html(
    raw_html: str,
    css_text: str,
    figures_dir: Optional[Path] = DEFAULT_FIGURES_DIR,
) -> str:
    """Apply preprint-draft layout classes, figure assets, and wrappers without altering manuscript wording."""
    html_doc = raw_html

    # Ensure root <html ... lang="en"> is explicitly present
    if not re.search(r"<html\b[^>]*\blang=", html_doc):
        html_doc = re.sub(r"<html\b", '<html lang="en"', html_doc, count=1)

    # 1. Replace Pandoc's default embedded <style> block with our stylesheet
    html_doc = re.sub(r"<style\b[^>]*>.*?</style>", "", html_doc, flags=re.DOTALL)
    style_block = f"<style>\n{css_text}\n</style>\n</head>"
    html_doc = html_doc.replace("</head>", style_block, 1)

    # 2. Insert honest unsubmitted preprint-draft top banner and tag H1 title + author/affiliation blocks
    banner_html = (
        '<div class="biorxiv-banner">'
        '<span class="biorxiv-banner-brand">Preprint Draft</span> '
        '<span class="biorxiv-banner-tag">Unsubmitted Manuscript — Neuroscience / Brain–Computer Interfaces</span>'
        "</div>\n"
    )
    html_doc = re.sub(
        r"<h1(\s+[^>]*?)?>",
        lambda m: f'{banner_html}<h1 class="manuscript-title"{m.group(1) or ""}>',
        html_doc,
        count=1,
    )
    html_doc = re.sub(
        r"<p>(<strong>Sora Kato</strong>¹.*?</p>)",
        r'<p class="author-block">\1',
        html_doc,
        count=1,
        flags=re.DOTALL,
    )
    html_doc = re.sub(
        r"<p>(¹ Graduate School of Human Sciences.*?</p>)",
        r'<p class="affiliation-block">\1',
        html_doc,
        count=1,
        flags=re.DOTALL,
    )

    # 3. Preprint Notice blockquote
    html_doc = re.sub(
        r"<blockquote>\s*(<p><em>Preprint Notice:.*?</p>)\s*</blockquote>",
        r'<blockquote class="preprint-notice">\1</blockquote>',
        html_doc,
        count=1,
        flags=re.DOTALL,
    )

    # 4. Wrap Abstract + Keywords section in .abstract-section
    html_doc = re.sub(
        r"(<h2[^>]*id=\"abstract\"[^>]*>Abstract</h2>.*?<p><strong>Keywords:</strong>.*?</p>)",
        r'<section class="abstract-section">\1</section>',
        html_doc,
        count=1,
        flags=re.DOTALL,
    )

    # 5. Insert <wbr> soft breaks inside long snake_case/path/metric <code> elements
    html_doc = _inject_code_wbr(html_doc)

    # 6. Wrap Table caption + <table> + optional *Note.* paragraph (supports Table 1..6 and Table S1..S4)
    def _wrap_table_group(match: re.Match[str]) -> str:
        table_id = match.group("tid")
        caption_inner = match.group("cap")
        table_elem = match.group("tbl")
        note_inner = match.group("note")
        parts = [
            f'<div class="table-block table-keep-together" data-table="{table_id}">',
            f'<p class="table-caption">{caption_inner}</p>',
            table_elem,
        ]
        if note_inner is not None:
            parts.append(f'<p class="table-note">{note_inner}</p>')
        parts.append("</div>")
        return "\n".join(parts)

    table_group_pattern = re.compile(
        r"<p>(?P<cap><strong>Table (?P<tid>[0-9A-Z]+)\.</strong>.*?)</p>\s*"
        r"(?P<tbl><table\b.*?</table>)"
        r"(?:\s*<p>(?P<note><em>Note\.</em>.*?)</p>)?",
        flags=re.DOTALL,
    )
    html_doc = table_group_pattern.sub(_wrap_table_group, html_doc)

    # 7. Wrap Figure 1 & Figure 2 blocks in <figure class="biorxiv-figure-spec">
    def _wrap_figure_block(match: re.Match[str]) -> str:
        fig_id = match.group("fid")
        caption_inner = match.group("fcap")
        asset_path = _find_figure_asset(fig_id, figures_dir)
        if asset_path is not None:
            data_uri = _encode_figure_data_uri(asset_path)
            visual_header = (
                f'<div class="figure-asset-wrap" data-asset="{asset_path.name}">'
                f'<img class="biorxiv-figure-img" src="{data_uri}" alt="Figure {fig_id}" />'
                "</div>"
            )
        else:
            visual_header = (
                '<div class="figure-placeholder-status">'
                f"Figure {fig_id} — Rendered Plot Image Not Yet Generated"
                "</div>"
            )
        return (
            f'<figure class="biorxiv-figure-spec" data-figure="{fig_id}">\n'
            f"{visual_header}\n"
            f'<p class="figure-caption-text">{caption_inner}</p>\n'
            "</figure>"
        )

    html_doc = re.sub(
        r"<p>(?P<fcap><strong>Figure (?P<fid>\d+)\.</strong>.*?)</p>",
        _wrap_figure_block,
        html_doc,
        flags=re.DOTALL,
    )

    # 8. Wrap References paragraphs in .references-list (stopping before Supplementary Material if present)
    if re.search(r'<h2[^>]*id="supplementary-material"', html_doc):
        html_doc = re.sub(
            r'(<h2[^>]*id="references"[^>]*>References</h2>\s*)(.*?)(\s*(?:<hr\s*/>\s*)?<h2[^>]*id="supplementary-material"[^>]*>Supplementary Material</h2>\s*)(.*?)(\s*</body>)',
            r'\1<div class="references-list">\2</div>\n<section class="supplementary-section">\3\4</section>\5',
            html_doc,
            count=1,
            flags=re.DOTALL,
        )
    else:
        html_doc = re.sub(
            r'(<h2[^>]*id="references"[^>]*>References</h2>\s*)(.*?)(\s*</body>)',
            r'\1<div class="references-list">\2</div>\3',
            html_doc,
            count=1,
            flags=re.DOTALL,
        )

    # 9. Wrap body prose segments (between </section> abstract and References) in .manuscript-two-col
    split_match = re.search(
        r'(</section>\s*)(.*?)(\s*(?:<hr\s*/>\s*)?<h2[^>]*id="references"[^>]*>References</h2>)',
        html_doc,
        flags=re.DOTALL,
    )
    if split_match:
        body_region = split_match.group(2)
        block_re = re.compile(
            r'(<div class="table-block\b.*?</div>|<figure class="biorxiv-figure-spec".*?</figure>)',
            flags=re.DOTALL,
        )
        segments: list[str] = []
        cursor = 0
        for bmatch in block_re.finditer(body_region):
            prose = body_region[cursor : bmatch.start()].strip()
            if prose:
                segments.append(f'<div class="manuscript-two-col">\n{prose}\n</div>')
            segments.append(bmatch.group(1))
            cursor = bmatch.end()
        tail_prose = body_region[cursor:].strip()
        if tail_prose:
            segments.append(f'<div class="manuscript-two-col">\n{tail_prose}\n</div>')
        new_body_region = "\n".join(segments)
        html_doc = (
            html_doc[: split_match.start(2)]
            + new_body_region
            + html_doc[split_match.end(2) :]
        )

    return html_doc


def render_biorxiv_html(
    input_md: Path = DEFAULT_INPUT_MD,
    css_path: Path = DEFAULT_CSS_PATH,
    figures_dir: Optional[Path] = DEFAULT_FIGURES_DIR,
) -> str:
    """Convert input Markdown to post-processed preprint-draft HTML5 + MathML string."""
    verify_protected_files()
    pandoc_bin = _resolve_binary(PANDOC_CANDIDATES, "pandoc")
    css_text = css_path.read_text(encoding="utf-8")

    cmd = [
        pandoc_bin,
        str(input_md),
        "--from=markdown+autolink_bare_uris",
        "--to=html5",
        "--standalone",
        "--math-method=mathml",
        "--metadata",
        "lang=en",
        "--metadata",
        "pagetitle=Spatial Representation Robustness of the Universal Brain Model",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    return _postprocess_pandoc_html(proc.stdout, css_text, figures_dir=figures_dir)


def count_pdf_pages(pdf_path: Path) -> int:
    """Count rendered PDF pages directly from the PDF page objects."""
    raw = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b", raw))


def build_biorxiv_pdf(
    input_md: Path = DEFAULT_INPUT_MD,
    css_path: Path = DEFAULT_CSS_PATH,
    output_pdf: Path = DEFAULT_OUTPUT_PDF,
    figures_dir: Optional[Path] = DEFAULT_FIGURES_DIR,
) -> Dict[str, object]:
    """Generate preprint-draft PDF offline on CPU (0 CU) and verify protected hashes."""
    verify_protected_files()
    chrome_bin = _resolve_binary(CHROME_CANDIDATES, "Google Chrome")
    html_doc = render_biorxiv_html(input_md=input_md, css_path=css_path, figures_dir=figures_dir)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agy_biorxiv_build_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        html_path = tmp_root / "manuscript.html"
        profile_dir = tmp_root / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_doc, encoding="utf-8")

        env = os.environ.copy()
        env["HOME"] = str(tmp_root)
        env["TMPDIR"] = str(tmp_root)

        cmd = [
            chrome_bin,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--export-tagged-pdf",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={output_pdf}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)

    if not output_pdf.is_file() or output_pdf.stat().st_size == 0:
        raise RuntimeError(f"PDF generation failed to produce non-empty file at {output_pdf}")

    verify_protected_files()
    page_count = count_pdf_pages(output_pdf)
    return {
        "output_pdf": str(output_pdf),
        "page_count": page_count,
        "size_bytes": output_pdf.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-CU preprint-draft PDF from paper/draft.md.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_MD, help="Input Markdown path")
    parser.add_argument("--css", type=Path, default=DEFAULT_CSS_PATH, help="Stylesheet path")
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Figures directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PDF, help="Output PDF path")
    args = parser.parse_args()

    summary = build_biorxiv_pdf(
        input_md=args.input,
        css_path=args.css,
        output_pdf=args.output,
        figures_dir=args.figures_dir,
    )
    print(
        f"Generated {summary['output_pdf']} "
        f"({summary['page_count']} pages, {summary['size_bytes']} bytes, 0 CU)."
    )


if __name__ == "__main__":
    main()
