# Building the preprint

[arXiv:2612.37633](https://arxiv.org/abs/2612.37633) · [PDF](https://arxiv.org/pdf/2612.37633) · [HTML](https://123yaroslav.github.io/debate-replays/paper.html)

From the repository root, run `python3 tools/build_paper.py` with a current TeX Live installation. The tested build uses pdfLaTeX, BibTeX and TeX Live 2026. A minimal TeX Live installation may need the Lato, Marcellus, Times and Helvetica fonts, fontaxes, PGF/TikZ, caption, microtype, booktabs, geometry, natbib, hyperref and AMS packages.

The build runs without shell escape. It typesets the paper, prepares an upload archive with the compiled bibliography, then typesets that archive in a fresh directory without the original BibTeX database. The script compares both PDFs byte for byte before replacing [the website PDF](../docs/paper.pdf). Different TeX installations can produce different PDFs.

- [main.tex](main.tex) contains the text, tables and the example in Figure 1.
- [numbers.tex](numbers.tex) holds the subset of generated values used by the paper. Run `python3 research/verify_paper.py` to check them against the aggregate results.
- [refs.bib](refs.bib) includes only the cited entries.
- [figures](figures/) contains the two quantitative plots. The [plot script](../research/eacl27/argmining/make_figures.py) reads summary tables.
- [acl.sty](acl.sty) and [acl_natbib.bst](acl_natbib.bst) come from the [ACL style files](https://github.com/acl-org/acl-style-files).

## Web edition

[The HTML build](../tools/build_reader.py) uses the v1 source ZIP and [the matching PDF](../docs/paper.pdf). It renders the TikZ panel from page 2 to preserve its layout and keeps both figures, all tables and the original numbering. Run these commands from the repository root with LaTeXML, Poppler and the Python package lxml installed. The ZIP can also be downloaded from the [v1.0.0 release](https://github.com/123yaroslav/debate-replays/releases/tag/v1.0.0) into `dist/`.

```sh
python3 tools/build_reader.py
python3 tools/check_site.py
```

The manuscript by Yaroslav Rogoza is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
