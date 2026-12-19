"""Build report/report.pdf from report/report.md (Markdown -> styled HTML -> PDF with headless Chrome).

Usage (from the project root):  .venv\\Scripts\\python tools\\report_to_pdf.py
Needs Google Chrome (or Microsoft Edge) installed.
"""
import re
import shutil
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "report" / "report.md"
HTML = ROOT / "report" / "report.html"
PDF = ROOT / "report" / "report.pdf"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            shutil.which("chrome") or "", shutil.which("msedge") or ""]

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.42; color: #1d1d1f; }
h1 { font-size: 21pt; color: #1F3A5F; margin: 0 0 4pt; }
h2 { font-size: 14.5pt; color: #1F3A5F; margin: 18pt 0 6pt; border-bottom: 1px solid #d5dbe3; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 12pt; color: #2E5A88; margin: 12pt 0 4pt; break-after: avoid; }
p, li { unicode-bidi: plaintext; }
td, th { unicode-bidi: plaintext; text-align: start; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f4f6; padding: 0 2px; border-radius: 2px; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; break-inside: avoid; }
th { background: #E8EEF6; }
th, td { border: 1px solid #B0B7C3; padding: 3pt 5pt; vertical-align: top; }
blockquote { margin: 6pt 0; padding: 2pt 10pt; border-left: 3px solid #9AA5B1; color: #555; font-style: italic; }
figure { margin: 8pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 105mm; }
figcaption { font-size: 9pt; color: #444; font-style: italic; margin-top: 3pt; }
"""


def main():
    text = MD.read_text(encoding="utf-8")
    # Python-Markdown needs a blank line before a list that follows a paragraph line
    text = re.sub(r"^((?![ \t]*(?:[-*]|\d+\.)\s).+)\n(?=[ \t]*(?:[-*]|\d+\.)\s)", r"\1\n\n", text, flags=re.M)
    # turn ![caption](path) lines into <figure> blocks with absolute file URLs
    def fig(m):
        src = (MD.parent / m.group(2)).resolve().as_uri()
        cap = markdown.markdown(m.group(1))[3:-4]  # inline formatting of the caption, without <p>
        return f'<figure><img src="{src}" alt="{m.group(1)}"><figcaption>{cap}</figcaption></figure>'
    text = re.sub(r"^!\[(.*)\]\((.*)\)\s*$", fig, text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    # English glosses after an Arabic cell: isolate them as left-to-right so brackets are not mirrored
    body = re.sub(r"<br>\s*(\[[^\]<]*\])", r'<br><span dir="ltr" style="unicode-bidi:isolate">\1</span>', body)
    HTML.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Report</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    browser = next(b for b in BROWSERS if b and Path(b).exists())
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=120,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    HTML.unlink()
    print("wrote", PDF)


if __name__ == "__main__":
    main()
