"""보고용 md(제목·표·목록·굵게·이미지)를 HTML로 바꿔 Edge 헤드리스로 PDF를 만든다.

사용: python md_to_pdf.py <입력.md> <출력.pdf>
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CSS = """
@page { size: A4; margin: 12mm 12mm 12mm 12mm; }
body { font-family: 'Malgun Gothic', sans-serif; font-size: 9.6pt; line-height: 1.45; color: #111; margin: 0; }
h1 { font-size: 15pt; margin: 0 0 6px; border-bottom: 2px solid #1f4e79; padding-bottom: 4px; color: #1f4e79; }
h2 { font-size: 11.5pt; margin: 12px 0 4px; color: #1f4e79; }
p { margin: 4px 0; }
ul { margin: 3px 0; padding-left: 16px; }
table { border-collapse: collapse; width: 100%; margin: 4px 0 6px; font-size: 8.8pt; page-break-inside: avoid; }
th, td { border: 1px solid #c4ccd6; padding: 2px 5px; text-align: right; }
th { background: #e8eef5; }
td:first-child, th:first-child { text-align: left; }
img { max-width: 100%; }
h2 { page-break-after: avoid; }
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def to_html(md: str, base: Path) -> str:
    out, table, items = [], [], []

    def flush():
        if table:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
                       + "</table>")
            table.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            items.clear()

    for ln in md.splitlines():
        if ln.startswith("|"):
            if items:
                flush()
            table.append(ln)
            continue
        if ln.startswith("- "):
            if table:
                flush()
            items.append(ln[2:])
            continue
        flush()
        m = re.match(r"!\[.*?\]\((.+?)\)", ln)
        if m:
            out.append(f'<img src="{(base / m.group(1)).resolve().as_uri()}">')
        elif ln.startswith("## "):
            out.append(f"<h2>{inline(ln[3:])}</h2>")
        elif ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
    flush()
    return f"<!DOCTYPE html><html lang='ko'><meta charset='utf-8'><style>{CSS}</style><body>{''.join(out)}</body></html>"


def main():
    src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(to_html(src.read_text(encoding="utf-8-sig"), src.parent), encoding="utf-8")
        dst.unlink(missing_ok=True)
        subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={dst}", page.as_uri()], check=True, capture_output=True, timeout=120)
    if not dst.exists():
        raise SystemExit("PDF가 만들어지지 않았습니다")
    print(f"PDF: {dst} ({dst.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
