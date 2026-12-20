"""Cross-check the static project's two figures, links and citation offline."""
from html.parser import HTMLParser
from pathlib import Path
import ast
import re
from verify_headlines import ARGUMENTS, read_csv

root = Path(__file__).resolve().parents[1]
site = root / 'docs'
html = (site / 'index.html').read_text(encoding='utf-8')
js = (site / 'study.js').read_text(encoding='utf-8')


class LinkCheck(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name not in ('href', 'src') or not value:
                continue
            if value.startswith('#'):
                assert f'id="{value[1:]}"' in html, value
            elif value.startswith('https://github.com/123yaroslav/debate-replays/'):
                suffix = re.split('/(?:tree|blob)/main/', value)[-1]
                assert (root / suffix).exists(), value
            elif not value.startswith('https://'):
                assert (site / value).exists(), value


def series(name):
    values = re.search(r'const ' + name + r'\s*=\s*(\[.*?\]);', js, re.S)
    return ast.literal_eval(values[1])


LinkCheck().feed(html)
assert (site / 'citation.bib').read_text().strip() == re.search(
    r'<pre id="bib">(.*?)</pre>', html, re.S)[1]
assert series('results') == [
    [model, row[0], list(row[7:10]), list(row[10:13])]
    for model, row in ARGUMENTS.items()]
assert series('paired') == [
    list(row.values()) for row in read_csv(root / 'data/exams.csv')]
assert (site / 'paper.pdf').read_bytes().startswith(b'%PDF')
print('Both website figures, local links, paper file and BibTeX checked.')
