"""Run "Fairness Perceptions Coding.ipynb" and export its results (no code) to a PDF.

Usage:  .venv/bin/python make_pdf.py
Output: Fairness Perceptions Results.pdf (next to this script)

Needs nbconvert, kaleido and Google Chrome.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "Fairness Perceptions Coding.ipynb"
OUTPUT = HERE / "Fairness Perceptions Results.pdf"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
]

EXTRA_CSS = """
<style>
  body { font-size: 11px; }
  /* keep every output (tables, figures) inside the page width */
  .jp-OutputArea-output img, .jp-RenderedImage img { max-width: 100% !important; height: auto !important; }
  .jp-OutputArea-output pre { white-space: pre-wrap; word-break: break-word; font-size: 9px; }
  .jp-Cell { break-inside: avoid-page; }
  /* captions: keep each one on the same page as the chart/table below it */
  .jp-MarkdownCell { break-after: avoid-page; }
  .jp-MarkdownCell h1 { font-size: 20px; margin: 0 0 6px; }
  .jp-MarkdownCell h2 { font-size: 15px; margin: 22px 0 4px; border-bottom: 1px solid #ccc; padding-bottom: 2px; }
  .jp-MarkdownCell h4 { font-size: 12px; margin: 18px 0 2px; }
  .jp-MarkdownCell p { margin: 0 0 4px; color: #444; }
  .jp-MarkdownCell .anchor-link { display: none; }
  @page { size: A4; margin: 12mm; }
</style>
"""


NOISE_PREFIXES = (
    "<matplotlib.",   # e.g. <matplotlib.legend.Legend at 0x...>
    "(array([",       # return value of plt.xticks()/plt.yticks()
    "PCA(",           # sklearn estimator reprs from .fit()
    "LogisticRegression(",
)


def keep_output(o):
    """False for warnings/download logs and incidental return values."""
    if o.output_type == "stream" and o.name == "stderr":
        return False
    if o.output_type == "stream" and re.match(r"(module \S+ loaded|model loaded|\[nltk_data\])", o.text.strip()):
        return False
    if o.output_type == "execute_result":
        text = o.data.get("text/plain", "")
        if text.startswith(NOISE_PREFIXES):
            return False
    return True


def clean(o):
    """Show np.float64(0.65) as 0.65."""
    if o.output_type == "execute_result":
        text = o.data.get("text/plain", "")
        m = re.fullmatch(r"np\.float\d+\((.*)\)", text)
        if m:
            o.data["text/plain"] = m.group(1)
    return o


def main():
    nb = nbformat.read(NOTEBOOK, as_version=4)

    # The first cell only pip-installs packages; skip it.
    if nb.cells and "pip install" in nb.cells[0].source:
        nb.cells.pop(0)

    # Render plotly figures as static PNGs so they show up in the PDF.
    setup = nbformat.v4.new_code_cell(
        "import plotly.io as pio\npio.renderers.default = 'png'\n"
        "pio.defaults.default_width, pio.defaults.default_height = 900, 700"
    )
    setup.metadata["tags"] = ["remove_cell"]
    nb.cells.insert(0, setup)

    print("Executing notebook (this loads the sentence encoder; may take a few minutes)...")
    NotebookClient(
        nb, timeout=1800, kernel_name="python3",
        resources={"metadata": {"path": str(HERE)}},
    ).execute()

    # Drop the helper cell, empty code cells and output noise.
    nb.cells = [c for c in nb.cells if "remove_cell" not in c.metadata.get("tags", [])]
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [clean(o) for o in c.outputs if keep_output(o)]
    nb.cells = [c for c in nb.cells if c.cell_type != "code" or c.outputs]

    exporter = HTMLExporter(exclude_input=True, exclude_input_prompt=True,
                            exclude_output_prompt=True)
    html, _ = exporter.from_notebook_node(nb)
    html = html.replace("</head>", EXTRA_CSS + "</head>", 1)
    html = html.replace("<title>Notebook</title>", "<title>Fairness Perceptions Results</title>")

    chrome = next((c for c in CHROME_CANDIDATES if c and os.path.exists(c)), None)
    if not chrome:
        sys.exit("Google Chrome not found; cannot print the PDF.")

    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "results.html"
        html_path.write_text(html, encoding="utf-8")
        subprocess.run([
            chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={OUTPUT}", "--virtual-time-budget=20000",
            html_path.as_uri(),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
