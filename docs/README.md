# docs

Sources of `../BASELINES_IMPLEMENTATION.pdf`.

- `chapters/*.md`: the text. Edit these.
- `build_pdf.py`, `style.css`: turn it into the PDF. The prompts, settings and file lists in the
  appendix are read from the code at build time.
- `generated/selftests/*.txt`: output of each `selftest.py`, shown in chapter 10 and appendix D.
  Not refreshed by the build: rerun a self-test and replace its file after changing a baseline.

`run_commands.md` and `build_commands_pdf.py` make `../RUN_COMMANDS.pdf`; `changes.md` and
`build_changes_pdf.py` make `../CHANGES_FROM_PAPERS.pdf` (what differs from the original papers).

Rebuild from `new_baselines/` with `python docs/build_pdf.py`. It needs `markdown`, `pygments`,
`pypdf`, and Chrome or Edge.
