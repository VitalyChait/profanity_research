#!/usr/bin/env bash
# Build main_v4.pdf from main_v4.tex, references.bib and generated_v4/ in a scratch folder (report/acl2027/build/).
# Needs pdflatex and bibtex on PATH (for example a user TeX Live in ~/.local/texlive/bin/x86_64-linux).
# The official acl.sty and acl_natbib.bst are fetched from github.com/acl-org/acl-style-files on first use.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${HERE}/build"
STYLE_URL="https://raw.githubusercontent.com/acl-org/acl-style-files/master"
export PATH="${HOME}/.local/texlive/bin/x86_64-linux:${PATH}"
command -v pdflatex >/dev/null && command -v bibtex >/dev/null || { echo "pdflatex and bibtex are needed" >&2; exit 1; }
mkdir -p "${BUILD}"
for f in acl.sty acl_natbib.bst; do
    [[ -s "${BUILD}/${f}" ]] || curl -sSfL --max-time 60 -o "${BUILD}/${f}" "${STYLE_URL}/${f}"
done
rm -rf "${BUILD}/generated_v4"
cp "${HERE}/main_v4.tex" "${HERE}/references.bib" "${BUILD}/"
cp -r "${HERE}/generated_v4" "${BUILD}/"
cd "${BUILD}"
run() { pdflatex -interaction=nonstopmode -halt-on-error main_v4.tex > pdflatex.log 2>&1 || { grep -m5 '^!' main_v4.log >&2; exit 1; }; }
run; bibtex main_v4 > bibtex.log 2>&1; run; run
grep -q "Rerun to get" main_v4.log && run
over=$(grep -c 'Overfull \\hbox' main_v4.log || true)
undef=$(grep -c 'undefined' main_v4.log || true)
cp main_v4.pdf "${HERE}/main_v4.pdf"
echo "$(grep -o 'Output written on main_v4.pdf ([0-9]* pages' main_v4.log | sed 's/.*(//') -> ${HERE}/main_v4.pdf (overfull lines: ${over}, undefined refs: ${undef})"
