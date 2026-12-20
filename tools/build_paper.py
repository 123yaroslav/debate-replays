"""Build the PDF and a minimal arXiv source ZIP. Run from any directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run, PIPE, STDOUT
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import re
import shutil

root = Path(__file__).resolve().parents[1]
src = root / 'paper'
site = root / 'docs'
dist = root / 'dist'
files = ('main.tex', 'numbers.tex', 'acl.sty', 'acl_natbib.bst',
         'figures/fig_position.pdf', 'figures/fig_gap.pdf')


def build(folder, bibtex=False):
    pdftex = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-no-shell-escape', 'main.tex']
    commands = [pdftex, ['bibtex', 'main'], pdftex, pdftex, pdftex] if bibtex else [pdftex] * 4
    for cmd in commands:
        p = run(cmd, cwd=folder, stdout=PIPE, stderr=STDOUT)
        if p.returncode:
            raise RuntimeError(p.stdout.decode(errors='replace')[-2400:])
    log = (folder / 'main.log').read_text(errors='replace')
    problems = [s for s in log.splitlines() if re.search(
        r'Overfull|undefined|multiply defined|Missing character|Font Warning|Rerun to get|Warning: Citation', s)]
    if problems:
        raise RuntimeError('\n'.join(problems))
    print(re.search(r'Output written on .*', log).group())
    return (folder / 'main.pdf').read_bytes()


def main():
    dist.mkdir(exist_ok=True)
    package = dist / 'debate-replays-arxiv.zip'
    with TemporaryDirectory() as d:
        work = Path(d)
        (work / 'figures').mkdir()
        for f in (*files, 'refs.bib'):
            shutil.copyfile(src / f, work / f)
        pdf = build(work, bibtex=True)
        with ZipFile(package, 'w') as archive:
            for f in (*files, 'main.bbl'):
                info = ZipInfo(f, date_time=(2026, 12, 20, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                archive.writestr(info, (work / f).read_bytes(), compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as d, ZipFile(package) as archive:
        archive.extractall(d)
        if build(Path(d)) != pdf:
            raise ValueError('The ZIP and source directory produced different PDFs.')
    (site / 'paper.pdf').write_bytes(pdf)
    print('Clean rebuild from ZIP matches the paper byte for byte.')


if __name__ == '__main__':
    main()
