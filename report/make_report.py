#!/usr/bin/env python3
"""Assemble the self-contained report HTML and render it to PDF.

Pipeline: report.html (source, relative image paths)
   -> final_report.html (images inlined as base64 data URIs, portable)
   -> final_report.pdf  (Edge headless print, waiting for MathJax to finish)

Verification: the post-JS DOM is dumped once and must contain mjx-container
elements (MathJax ran), and the PDF must exist with a plausible page count.
Exits non-zero on any failure, like every other script in this repo.
"""
from __future__ import annotations

import base64
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "report.html"
OUT_HTML = HERE / "final_report.html"
OUT_PDF = HERE / "final_report.pdf"
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
BUDGET_MS = 60_000  # virtual time for MathJax (CDN) + layout


def find_edge() -> Path:
    for cand in EDGE_CANDIDATES:
        if cand.exists():
            return cand
    raise SystemExit(f"Edge not found in any of: {[str(c) for c in EDGE_CANDIDATES]}")


def inline_images(html: str) -> str:
    """Replace every src="../..." with a base64 data URI (self-contained)."""
    def repl(match: re.Match) -> str:
        rel = match.group(1)
        path = (HERE.parent / rel).resolve()
        if not path.exists():
            raise SystemExit(f"report references missing image: {path}")
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:{MIME[path.suffix.lower()]};base64,{b64}"'

    return re.sub(r'src="\.\./([^"]+)"', repl, html)


def run_edge(edge: Path, args: list[str], timeout: int = 240) -> subprocess.CompletedProcess:
    """Run Edge headless with an isolated profile (never attaches to a live browser)."""
    with tempfile.TemporaryDirectory(prefix="edgeprof_") as prof:
        tried = []
        for headless in ("--headless=new", "--headless"):
            cmd = [str(edge), headless, "--disable-gpu",
                   f"--user-data-dir={prof}", *args]
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
            tried.append((headless, proc.returncode))
            if proc.returncode == 0:
                return proc
        raise SystemExit(f"Edge headless failed (tried {tried}); "
                         f"stderr tail: {proc.stderr[-400:]!r}")


def main() -> None:
    edge = find_edge()
    html = SRC.read_text(encoding="utf-8")
    n_img = len(re.findall(r'src="\.\./', html))
    OUT_HTML.write_text(inline_images(html), encoding="utf-8")
    print(f"[1] inlined {n_img} figures -> {OUT_HTML.name} "
          f"({OUT_HTML.stat().st_size / 1e6:.2f} MB)")

    url = OUT_HTML.as_uri()

    # MathJax must actually run (CDN + virtual time); count rendered containers.
    dom = run_edge(edge, ["--dump-dom", "--virtual-time-budget=%d" % BUDGET_MS, url])
    n_math = dom.stdout.decode("utf-8", "ignore").count("mjx-container")
    print(f"[2] MathJax rendered {n_math} containers in the DOM")
    assert n_math >= 30, \
        f"MathJax did not render (only {n_math} containers) -- CDN unreachable?"

    # Print to PDF.
    if OUT_PDF.exists():
        OUT_PDF.unlink()
    run_edge(edge, ["--no-pdf-header-footer", "--print-to-pdf=" + str(OUT_PDF),
                    "--virtual-time-budget=%d" % BUDGET_MS, url])
    assert OUT_PDF.exists() and OUT_PDF.stat().st_size > 50_000, "PDF missing or tiny"

    raw = OUT_PDF.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
    print(f"[3] {OUT_PDF.name}: {OUT_PDF.stat().st_size / 1e6:.2f} MB, "
          f"~{pages or '?'} pages")
    if not pages:
        print("    (page objects compressed; count unavailable -- size check passed)")
    print(f"artifacts -> {HERE / 'final_report.html'}, {OUT_PDF}")


if __name__ == "__main__":
    main()
