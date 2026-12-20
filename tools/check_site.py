"""Cross-check the static project’s figures, links and citation offline."""

from html.parser import HTMLParser
from pathlib import Path
import re
from site_figures import update
from verify_headlines import read_csv

root = Path(__file__).resolve().parents[1]
site = root / "docs"
html = (site / "index.html").read_text(encoding="utf-8")


class LinkCheck(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name not in ("href", "src") or not value:
                continue
            if value.startswith("#"):
                assert f'id="{value[1:]}"' in html, value
            elif value.startswith("https://github.com/123yaroslav/debate-replays/"):
                suffix = re.split("/(?:tree|blob)/main/", value)[-1]
                assert (root / suffix).exists(), value
            elif not value.startswith("https://"):
                assert (site / value).exists(), value


LinkCheck().feed(html)
assert (site / "citation.bib").read_text().strip() == re.search(
    r'<pre id="bib" hidden>(.*?)</pre>', html, re.S
)[1]
assert update(html) == html, "Rebuild with python tools/site_figures.py --write"
rows = read_csv(root / "data/arguments.csv")
n = len(rows)
a, b = [sum(r[key] for r in rows) for key in ("votes", "none")]
assert f"<strong>{n}</strong>" in html and f"<strong>{16 * n:,}</strong>" in html
assert f"{a} times with votes and {b} times without, in {8 * n:,} replays" in html
assert "794 of 872 traces (91.1%)" in html and "37 of 872 explanations (4.2%)" in html
assert (site / "paper.pdf").read_bytes().startswith(b"%PDF")
print(
    "Switch chart, five result tables, totals, local links, paper file and BibTeX checked."
)
