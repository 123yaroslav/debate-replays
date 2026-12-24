"""Generate the project's HTML reading copy of arXiv:2612.37633v1.

Uses the author's release files. All changes to the TeX take place in a
temporary directory. The PDF and the submission ZIP stay untouched.
"""
from pathlib import Path
from shutil import copyfile
from subprocess import run, STDOUT, PIPE
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lxml import etree, html

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'docs'
ZIP = ROOT / 'dist/debate-replays-arxiv.zip'
ARXIV = 'https://arxiv.org/abs/2612.37633'
PDF = 'https://arxiv.org/pdf/2612.37633'


def convert(work):
    with ZipFile(ZIP) as z:
        for name in ('main.tex', 'main.bbl', 'numbers.tex', 'figures/fig_position.pdf',
                     'figures/fig_gap.pdf'):
            z.extract(name, work)
            if name != 'main.bbl' and (work / name).read_bytes() != (ROOT / 'paper' / name).read_bytes():
                raise ValueError(f'ZIP and v1 sources disagree on {name}')

    def command(*args):
        p = run(args, cwd=work, stdout=PIPE, stderr=STDOUT, text=True, errors='replace')
        lines = p.stdout.splitlines()
        errors = [line for line in lines if line.startswith(('Error:', 'Fatal:'))]
        if p.returncode or errors:
            raise RuntimeError('\n'.join(errors + lines[-16:]))
        for line in lines:
            if line.startswith(('Warning:', 'Conversion complete', 'Postprocessing complete')):
                print(line)

    # In v1, Figure 1a occupies x=68..270, y=68..302 pt on page 2.
    # Render the whole panel instead of interpreting nested TikZ nodes as SVG.
    command('pdftoppm', '-f', '2', '-l', '2', '-singlefile', '-png', '-r', '360',
            '-x', '340', '-y', '340', '-W', '1010', '-H', '1170', str(SITE / 'paper.pdf'),
            'figures/example')
    for name in ('fig_gap', 'fig_position'):
        command('pdftoppm', '-singlefile', '-png', '-r', '360', f'figures/{name}.pdf',
                f'figures/{name}')
    main = work / 'main.tex'
    original = main.read_text()
    tex = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{natbib,hyperref,graphicx,booktabs,amsmath,amssymb,array}
\graphicspath{{figures/}}
\input{numbers}
""" + original[original.index(r'\title{'):original.index(r'\hypersetup{')]
    tex += original[original.index(r'\begin{document}'):original.index(r'\begin{minipage}')]
    tex += r"""\includegraphics[alt={GLM chose C four times with votes hidden and B four times when both peers voted B. A separate reply credited arguments that the peers never gave.}]{example.png}
\includegraphics[alt={Across five models, reported mentions fall below the estimated share requiring votes by 16 to 48 percentage points. A separate checklist yields much higher rates.}]{fig_gap.png}
"""
    tex += original[original.index(r'\caption{'):]
    tex = tex.replace(r'~\said\ ', ' (circle) ').replace(r'~\tallymark.', ' (double bar).')
    tex = tex.replace(r'\includegraphics[width=\columnwidth]{fig_position.pdf}',
                      r'\includegraphics[alt={Two votes alone have a larger effect on lone dissenters than on majority members. Original reasons raise adoption among majority members.}]{fig_position.png}')
    main.write_text(tex)
    command('latexml', '--includestyles', '--dest=paper.xml', 'main.tex')
    command('latexmlpost', '--format=html5', '--dest=web/index.html', 'paper.xml')
    return work / 'web/index.html'


def wrap(node, tag, **attrs):
    container = etree.Element(tag, attrs)
    node.getparent().replace(node, container)
    container.append(node)
    return container


def render(path):
    doc = html.fromstring(path.read_text(encoding='utf-8'), parser=html.HTMLParser(remove_comments=True))
    if doc.find_class('ltx_ERROR') or doc.find_class('ltx_missing'):
        raise ValueError('Unresolved LaTeXML markup')
    for kind, n in [('ltx_figure', 2), ('ltx_graphics', 3), ('ltx_table', 6), ('ltx_bibitem', 41)]:
        if len(doc.find_class(kind)) != n:
            raise ValueError(f'Expected {n} items of class {kind}')
    head = doc.find('head')
    for link in head.findall('link'):
        head.remove(link)
    etree.SubElement(head, 'link', rel='stylesheet', href='reader.css')
    etree.SubElement(head, 'link', rel='canonical', href=ARXIV)
    etree.SubElement(head, 'link', rel='icon', href='favicon.svg')
    landing = html.fromstring((SITE / 'index.html').read_text())
    for tag in landing.xpath('//meta[starts-with(@name,"citation_") or @name="description" or @name="author"'
                             ' or @name="twitter:card" or starts-with(@property,"og:")]'):
        if tag.get('property') == 'og:url':
            tag.set('content', tag.get('content') + 'paper.html')
        head.append(tag)
    article = doc.find('.//article')
    article.set('id', 'top')
    nav = html.fragment_fromstring(
        '<nav aria-label="Sections"><a class="name" href="./">Debate Replays</a>'
        '<a href="#S3">Method</a><a href="#S4">Results</a>'
        '<a href="#bib">References</a></nav>')
    article.addprevious(nav)
    doc.find_class('ltx_authors')[0].addnext(html.fragment_fromstring(
        f'<div class="sources"><a href="{ARXIV}">arXiv:2612.37633</a>'
        f'<a href="{PDF}">PDF</a><a href="citation.bib" download>BibTeX</a></div>'))
    footer = doc.find('.//footer')
    footer.clear()
    footer.append(html.fragment_fromstring(
        f'<div>Author’s HTML edition of <a href="{ARXIV}v1">arXiv:2612.37633v1</a> · '
        '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · '
        '<a href="#top">Back to top</a></div>'))

    for figure in doc.find_class('ltx_figure'):
        panels = etree.Element('div', {'class': 'panels'})
        caption = figure.find('figcaption')
        for img in figure.xpath('.//img'):
            if not img.get('alt') or img.get('alt') == 'Refer to caption':
                raise ValueError('Missing description')
            file = Path(img.get('src'))
            if file.parent != Path('figures') or file.suffix != '.png':
                raise ValueError(f'Unexpected figure path {file}')
            slot = etree.SubElement(panels, 'div', {'class': 'scroll'})
            toggle = etree.SubElement(slot, 'details')
            summary = etree.SubElement(toggle, 'summary', title='Enlarge or shrink the figure')
            summary.append(img)
            etree.SubElement(summary, 'span', {'class': 'enlarge'}).text = 'Tap to enlarge'
            etree.SubElement(toggle, 'span', {'class': 'hint'}).text = 'Select the figure again to shrink it.'
        for child in list(figure):
            figure.remove(child)
        figure.extend([panels, caption])
    for i, table in enumerate(doc.find_class('ltx_table'), 1):
        note = etree.Element('div', {'class': 'swipe'})
        note.text = 'Swipe across the table to see all columns →'
        table.insert(0, note)
        for cell in table.xpath('.//*[@style]'):
            del cell.attrib['style']
        for body in table.findall('.//table'):
            # LaTeXML's inferred headings vary between subtables. All of
            # ours use one or two header rows followed by labelled records.
            rows = body.findall('.//tr')
            title_rows = 2 if rows[0].xpath('./*[@colspan]') else 1
            for row_index, row in enumerate(rows):
                for j, cell in enumerate(row):
                    if row_index < title_rows:
                        cell.tag = 'th'
                        cell.set('scope', 'colgroup' if cell.get('colspan') else 'col')
                        cell.set('class', cell.get('class', '') + ' header')
                    elif cell.get('colspan') is None:
                        cell.tag = 'th' if j == 0 else 'td'
                        if j == 0:
                            cell.set('scope', 'row')
            wrap(body, 'div', tabindex='0', role='region',
                 **{'class': 'scroll', 'aria-label': f'Table {i}'})
    for url in doc.xpath('//a/@href'):
        if url.startswith('#') and doc.get_element_by_id(url[1:], None) is None:
            raise ValueError(f'Broken cross-reference {url}')
    rendered = html.tostring(doc, encoding='unicode', doctype='<!doctype html>')
    return '\n'.join(line.rstrip() for line in rendered.splitlines()).rstrip() + '\n'


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        path = convert(Path(temp))
        edition = render(path)
        (SITE / 'figures').mkdir(exist_ok=True)
        for img in html.fromstring(edition).find_class('ltx_graphics'):
            name = img.get('src')
            copyfile(path.parent / name, SITE / name)
        (SITE / 'paper.html').write_text(edition, encoding='utf-8')
    print('Wrote the v1 web edition to docs/paper.html.')
