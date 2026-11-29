# Comparison paper (submission source)

The Dec 4 2026 submission: *Does Anything Beat a System Prompt? A Matched, Cost-Aware Comparison of Safety Interventions for Teen-Facing Language Models*, by Vitaly Chait.

The original registered-design manuscript, `report/paper.md` and `report/main.tex`, is kept unchanged.

| File | Role |
|---|---|
| `main.tex` | The paper: two-column, 10 pt, at least 8 pages. |
| `references.bib` | Bibliography. Entries added for this paper were checked against arXiv, ACL Anthology, NeurIPS/ICLR proceedings and publisher pages on 2026-11-29. |
| `make_tables.py` | Writes `generated/*.tex`: every table, plus `numbers.tex`, which holds the in-text numbers as macros. Each value is read from an archived CSV under `results/`. |
| `make_figures.py` | Writes `figures/*.pdf` (and `.png` previews) from the same CSVs. |
| `NUMBERS.md` | Where each number that is *not* generated comes from, and which ones to re-check after a new seed. |

## Rebuild

```bash
.venv/bin/python report/comparison/make_tables.py    # tables + numbers.tex
.venv/bin/python report/comparison/make_figures.py   # figures
cd report/comparison && tectonic main.tex            # PDF (runs BibTeX itself)
```

Both scripts pick up every seed root that exists (`results/method_comparison_test_v2`, `_v2s1`, `_v2s2`). They prefer the newest pooled seed analysis (`results/method_comparison_seeds_v3/analysis`, otherwise `_v2`). So after a new seed is pulled and pooled, rerunning the three commands updates the whole paper.

**Getting `tectonic`.** It is a single binary with no root install. Run this yourself, since the agent's sandbox may block downloading executables:

```bash
curl --proto '=https' --tlsv1.2 -fsSL https://drop-sh.fullyjustified.net | sh   # official installer; puts ./tectonic in the current dir
mv tectonic ~/.local/bin/
```

**Alternative: Overleaf.** Upload this folder with `generated/` and `figures/`, set the main file to `main.tex`, and compile with pdfLaTeX.
