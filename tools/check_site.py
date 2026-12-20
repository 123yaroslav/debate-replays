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
details = "\n".join(re.findall(r"<details\b.*?</details>", html, re.S))
assert f"{n} split decisions" in details and f"{16 * n:,} replays" in details
assert f"{a} times with votes and {b} times without, in {8 * n:,} replays" in details
assert "794 of 872 traces (91.1%)" in details and "37 of 872 explanations (4.2%)" in details
assert (site / "paper.pdf").read_bytes().startswith(b"%PDF")
print(
    "Switch chart, five result tables, totals, local links, paper file and BibTeX checked."
)
