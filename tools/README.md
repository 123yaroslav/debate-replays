# Reproducing the study

Run the following commands from the repository root with Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify_headlines.py data
python research/verify_paper.py
python tools/check_site.py
```

The checks run offline after installation.

- [Decision counts](../data/) reproduce the first table, including the topic bootstrap and sensitivity checks. Counts for the exam replies reproduce the paired comparison in the second table. Checking the labels themselves requires the underlying texts.
- [Aggregate results](../research/) supply the numeric values in the paper. The verifier also checks the local hashes of the [analysis plans](../research/eacl27/argmining/plan_record.md).
- [Paper sources](../paper/) build the preprint and an upload archive with pdfLaTeX and BibTeX.
- [Website files](../docs/) include a static copy of the paper. After changing the data, rebuild the charts and tables with `python tools/site_figures.py --write` and run `python tools/check_site.py`.

To preview the site, run `python3 -m http.server 8000 --directory docs --bind 127.0.0.1` and open [localhost:8000](http://127.0.0.1:8000/). Figures and typefaces load locally.

The [paper license](https://creativecommons.org/licenses/by/4.0/) covers the manuscript. See [benchmark provenance](../research/README.md#benchmark-provenance) for source terms. The [ACL style files](https://github.com/acl-org/acl-style-files) and [fonts](../docs/fonts/) retain their respective terms.
