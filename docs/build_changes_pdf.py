"""Builds CHANGES_FROM_PAPERS.pdf from docs/changes.md:  python docs/build_changes_pdf.py"""
import os

import build_pdf as b

OUT = os.path.join(b.ROOT, "CHANGES_FROM_PAPERS.pdf")
CSS = """
@page { margin: 16mm 16mm 15mm 16mm; @top-right { content: none; } }
@page :first { margin: 16mm 16mm 15mm 16mm; @bottom-center { content: counter(page); } }
body { font-size: 9.6pt; } h1 { break-before: auto; } h2 { margin-top: 15pt; }
td:first-child { width: 19%; } td:last-child { width: 23%; }
.first td:first-child { width: auto; }
"""

with open(os.path.join(b.HERE, "changes.md"), encoding="utf-8") as f:
    body = b.to_html(f.read().replace("{{date}}", b.DATE))
# the legend and the summary table have other columns than the comparison tables
cut = body.index("<h2>2.")
body = "<div class='first'>%s</div>%s" % (body[:cut], body[cut:])
CSS += ".first td:last-child { width: auto; }"
b.render("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>What we changed from "
         "the original papers</title><style>%s%s</style></head><body>%s</body></html>"
         % (b.CSS, CSS, body), OUT)
print("%s: %d pages" % (OUT, len(b.PdfReader(OUT).pages)))
