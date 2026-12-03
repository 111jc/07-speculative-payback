# Bilingual IEEEtran research report

Both entry points use IEEEtran conference double columns, one bilingual body, one bibliography, the same formula definitions, the same table row files and the same figure. The numbered citations use the IEEEtran BibTeX style. The report is a preprint accompanying a software release.

From the repository root, regenerate the paper's shared numerical inputs and compile both editions:

```sh
uv run --frozen python scripts/reproduce.py report
python scripts/paper_data.py
cd paper
tectonic -X compile paper-en.tex
tectonic -X compile paper-zh.tex
```

Alternatively run XeLaTeX, BibTeX, XeLaTeX, XeLaTeX on each basename in this directory. A TeX distribution with IEEEtran, xeCJK and a recognized Chinese serif/sans font pair is required. CJK choices appear in preamble.tex. Compiled release PDFs embed their fonts. Different font availability or TeX versions can change page breaks. SHA-256 authenticates the released PDF bytes. For the audited build set SOURCE_DATE_EPOCH=1796256000 (UTC 2026-12-03) with Tectonic 0.17.0. The figure and all tables are produced from the bundled data.
