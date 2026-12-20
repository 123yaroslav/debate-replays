# Building the preprint

From the repository root, run `python3 tools/build_paper.py` with a current TeX Live installation. The tested build uses pdfLaTeX, BibTeX and TeX Live 2026. A minimal TeX Live installation may need the Lato, Marcellus, Times and Helvetica fonts, PGF/TikZ, caption, microtype, booktabs, geometry, natbib, hyperref and AMS packages.

The build runs without shell escape. It typesets the paper, prepares an upload archive with the compiled bibliography, then typesets that archive in a fresh directory without the original BibTeX database. The script compares both PDFs byte for byte before replacing [the website PDF](../docs/paper.pdf). Different TeX installations can produce different PDFs.

- [main.tex](main.tex) contains the text, tables and the example in Figure 1.
- [numbers.tex](numbers.tex) holds the subset of generated values used by the paper. Run `python3 research/verify_paper.py` to check them against the aggregate results.
- [refs.bib](refs.bib) includes only the cited entries.
- [figures](figures/) contains the two quantitative plots. The [plot script](../research/eacl27/argmining/make_figures.py) reads summary tables.
- [acl.sty](acl.sty) and [acl_natbib.bst](acl_natbib.bst) come from the [ACL style files](https://github.com/acl-org/acl-style-files).

The manuscript by Yaroslav Rogoza is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
