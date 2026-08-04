# JMLR submission source

`main.tex` is written against the JMLR article format (`jmlr2e.sty`).

## Missing style file

`jmlr2e.sty` is not vendored here: jmlr.org/format/jmlr2e.sty returned 404 at
the time of writing. Obtain it from the JMLR author-instructions page, or
install the CTAN `jmlr` bundle, and place it in this directory. Then:

    pdflatex main && bibtex main && pdflatex main && pdflatex main

No LaTeX toolchain was available in the authoring environment, so the source
has been checked structurally (balanced environments and braces, every
citation key resolved against refs.bib, no orphan entries) but not compiled.

## Provenance

Every number traces to a JSON in the repository root or in
`explore_outputs/`. `REPORT.md` is the full lab report, including the
retractions summarised in the paper's scope-boundaries section and the
reconciliation scripts that assert each reported value equals its source.
