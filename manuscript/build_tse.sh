#!/usr/bin/env bash
# P6: build main_tse.pdf and supplement_tse.pdf in a temp dir (aux files outside the Drive-synced folder);
# hard gate: main_tse.pdf <= 12 pages (IEEE CS MOPC threshold, references and biography included).
set -e
cd "$(dirname "$0")"
B="${TEMP:-/tmp}/p17tse"; mkdir -p "$B"; cp refs_tse.bib "$B/"
for doc in main_tse supplement_tse; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$B" "$doc.tex" >/dev/null || { tail -30 "$B/$doc.log"; exit 1; }
  (cd "$B" && bibtex "$doc" >/dev/null 2>&1 || true)
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$B" "$doc.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$B" "$doc.tex" >/dev/null
  cp "$B/$doc.pdf" .
  echo "$doc: $(grep -o 'Output written.*(.*pages' "$B/$doc.log" | grep -o '[0-9]* pages')"
  grep -iE "LaTeX Warning|Citation.*undefined|Reference.*undefined|Overfull|Undefined control" "$B/$doc.log" | head -20 || true
done
P=$(python -c "import pypdf;print(len(pypdf.PdfReader('main_tse.pdf').pages))")
echo "main_tse pages (pypdf): $P"
[ "$P" -le 12 ] || { echo "PAGE GATE FAIL: $P > 12"; exit 2; }
