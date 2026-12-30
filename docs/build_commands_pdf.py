"""Builds RUN_COMMANDS.pdf from docs/run_commands.md:  python docs/build_commands_pdf.py"""
import os

import build_pdf as b

OUT = os.path.join(b.ROOT, "RUN_COMMANDS.pdf")
CSS = """
@page :first { margin: 20mm 18mm 18mm 18mm; @bottom-center { content: counter(page); } }
@page { @top-right { content: none; } }
pre { font-size: 7.1pt; } h1 { break-before: auto; } h2 { margin-top: 15pt; }
"""

with open(os.path.join(b.HERE, "run_commands.md"), encoding="utf-8") as f:
    body = b.to_html(f.read())
b.render("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Run commands: the "
         "six baselines</title><style>%s%s</style></head><body>%s</body></html>"
         % (b.CSS, CSS, body), OUT)
print(OUT)
