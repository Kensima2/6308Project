#!/usr/bin/env python3
"""Assemble the self-contained report HTML and render it to PDF.

Pipeline: report.html (source, relative image paths)
   -> final_report.html (images inlined as base64 data URIs, portable)
   -> final_report.pdf  (Edge headless print, waiting for MathJax to finish)

Verification: when Edge returns a DOM dump, it must contain mjx-container
elements (MathJax ran); some Edge builds (e.g. 156) return no stdout for
--dump-dom, in which case the rendered PDF is probed for raw TeX markers via
pdftotext when available. The PDF must exist with a plausible size/page count.
Exits non-zero on any failure, like every other script in this repo.
"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
import tempfile
import time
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


def run_edge(edge: Path, args: list[str], profile: Path,
             timeout: int = 240) -> subprocess.CompletedProcess:
    """Run Edge headless with a caller-owned isolated profile.

    The profile must outlive this call: on Windows Edge may return before its
    child process has finished writing the PDF, so deleting the profile here
    would abort the write.
    """
    tried = []
    for headless in ("--headless=new", "--headless"):
        cmd = [str(edge), headless, "--disable-gpu",
               f"--user-data-dir={profile}", *args]
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        tried.append((headless, proc.returncode))
        if proc.returncode == 0:
            return proc
    raise SystemExit(f"Edge headless failed (tried {tried}); "
                     f"stderr tail: {proc.stderr[-400:]!r}")


def wait_for_pdf(pdf: Path, timeout: int = 120) -> bool:
    """Wait for Edge's child process to finish writing a complete PDF."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if pdf.exists() and pdf.stat().st_size > 50_000:
                size = pdf.stat().st_size
                with pdf.open("rb") as fh:
                    fh.seek(max(0, size - 2048))
                    if b"%%EOF" in fh.read():
                        return True
        except OSError:
            pass
        time.sleep(1)
    return False


def pdf_text(pdf: Path) -> str | None:
    """Best-effort PDF text extraction; None when pdftotext is unavailable."""
    tool = shutil.which("pdftotext")
    if tool is None:
        return None
    proc = subprocess.run([tool, str(pdf), "-"], capture_output=True, timeout=120)
    return proc.stdout.decode("utf-8", "ignore") if proc.returncode == 0 else None


def main() -> None:
    edge = find_edge()
    html = SRC.read_text(encoding="utf-8")
    n_img = len(re.findall(r'src="\.\./', html))
    OUT_HTML.write_text(inline_images(html), encoding="utf-8")
    print(f"[1] inlined {n_img} figures -> {OUT_HTML.name} "
          f"({OUT_HTML.stat().st_size / 1e6:.2f} MB)")

    url = OUT_HTML.as_uri()

    # DOM probe: separate profile. Edge 156 may leave a child holding the
    # profile after --dump-dom, and a reused profile then swallows the print.
    dom_prof = Path(tempfile.mkdtemp(prefix="edgeprof_dom_"))
    try:
        dom_text = run_edge(edge, ["--dump-dom", "--virtual-time-budget=%d" % BUDGET_MS,
                                   url], dom_prof).stdout.decode("utf-8", "ignore")
    finally:
        # Edge may leave a Crashpad child holding the profile; a failed cleanup
        # must not fail the build after the PDF exists. Best effort only.
        shutil.rmtree(dom_prof, ignore_errors=True)
    if dom_text.strip():
        n_math = dom_text.count("mjx-container")
        print(f"[2] MathJax rendered {n_math} containers in the DOM")
        assert n_math >= 30, \
            f"MathJax did not render (only {n_math} containers) -- CDN unreachable?"
    else:
        print("[2] --dump-dom returned no output; skipping the DOM probe")

    # Print to PDF; keep the profile alive until the child has written the file.
    pdf_profile = Path(tempfile.mkdtemp(prefix="edgeprof_pdf_"))
    try:
        if OUT_PDF.exists():
            OUT_PDF.unlink()
        run_edge(edge, ["--no-pdf-header-footer", "--print-to-pdf=" + str(OUT_PDF),
                        "--virtual-time-budget=%d" % BUDGET_MS, url], pdf_profile)
        assert wait_for_pdf(OUT_PDF), "PDF missing or tiny"
    finally:
        shutil.rmtree(pdf_profile, ignore_errors=True)

    raw = OUT_PDF.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
    print(f"[3] {OUT_PDF.name}: {OUT_PDF.stat().st_size / 1e6:.2f} MB, "
          f"~{pages or '?'} pages")
    if not pages:
        print("    (page objects compressed; count unavailable -- size check passed)")

    # If the DOM probe was unavailable, make sure the PDF does not still
    # contain literal TeX source (the failure mode MathJax would leave behind).
    txt = pdf_text(OUT_PDF)
    if txt is None:
        print("[4] pdftotext not found; skipped the raw-TeX probe")
    else:
        n_raw = txt.count("\\(") + txt.count("\\frac")
        print(f"[4] PDF text probe: {n_raw} raw TeX markers")
        assert n_raw == 0, "MathJax did not render -- raw TeX found in the PDF"

    print(f"artifacts -> {HERE / 'final_report.html'}, {OUT_PDF}")


if __name__ == "__main__":
    main()
