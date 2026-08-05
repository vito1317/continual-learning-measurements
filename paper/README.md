# JMLR paper source

`main.tex` uses the maintained CTAN `jmlr` class. The older `jmlr2e.sty` route
is not used or vendored.

## Build

The checked-in `main.pdf` is an 11-page build of the current source. It was
compiled with Tectonic:

    tectonic --keep-logs --keep-intermediates main.tex

The build resolves the BibTeX bibliography automatically. The current source
has no overfull boxes or unresolved citations/references; the remaining
underfull-box notices come from deliberate paragraph wrapping in the
three-column failure-ledger table.

## Provenance

Every number traces to a JSON in the repository root or in
`explore_outputs/`. `REPORT.md` is the full lab report, including the
retractions summarised in the paper's scope-boundaries section and the
reconciliation scripts that assert each reported value equals its source.
