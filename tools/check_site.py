"""Cross-check the static project’s figures, links and citation offline."""

from html.parser import HTMLParser
from pathlib import Path
import re
from site_figures import update
from verify_headlines import read_csv

root = Path(__file__).resolve().parents[1]
site = root / "docs"
html = (site / "index.html").read_text(encoding="utf-8")
reader = (site / "paper.html").read_text(encoding="utf-8")
bib = (site / "citation.bib").read_text(encoding="utf-8").strip()
paper_id = "2612.37633"
abstract = f"https://arxiv.org/abs/{paper_id}"
pdf = f"https://arxiv.org/pdf/{paper_id}"
doi = f"10.48550/arXiv.{paper_id}"


class LinkCheck(HTMLParser):
    def check(self, source):
        self.source = source
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name not in ("href", "src") or not value:
                continue
            if value.startswith("#"):
                assert f'id="{value[1:]}"' in self.source, value
            elif value.startswith("https://github.com/123yaroslav/debate-replays/"):
                suffix = re.split("/(?:tree|blob)/main/", value)[-1]
                assert (root / suffix).exists(), value
            elif not value.startswith("https://"):
                assert (site / value).exists(), value


for page in (html, reader):
    LinkCheck().check(page)
    assert f'href="{abstract}"' in page and f'href="{pdf}"' in page
    assert f'name="citation_doi" content="{doi}"' in page
assert 'href="paper.html"' in html
assert reader.count('class="ltx_graphics ') == 3
for source in (bib, (root / "CITATION.cff").read_text()):
    assert abstract in source and doi in source
for path in ("README.md", "paper/README.md"):
    source = (root / path).read_text()
    assert abstract in source and pdf in source and "/debate-replays/paper.html" in source
assert bib == re.search(r'<pre id="bib" hidden>(.*?)</pre>', html, re.S)[1]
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
    "Switch chart, five result tables, totals, local links, paper files, arXiv and citations checked."
)
