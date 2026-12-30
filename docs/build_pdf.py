"""Builds BASELINES_IMPLEMENTATION.pdf from docs/chapters/*.md and from the code itself.

    python docs/build_pdf.py            (run from new_baselines/)

Needs: markdown, pygments, pypdf, and Chrome or Edge (used to print HTML to PDF).
Appendix A-B (prompts), C (settings), D (self-test checks) and E (files) are generated:
prompts and settings from the code, checks from docs/generated/selftests/*.txt.
"""
import ast
import datetime
import glob
import html
import json
import os
import re
import subprocess
import sys
import tempfile

import markdown
from pypdf import PdfReader, PdfWriter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "BASELINES_IMPLEMENTATION.pdf")
DATE = datetime.date.today().strftime("%d %B %Y").lstrip("0")
UID = "entertainment_31"                  # a train scenario with few, short facts
FOLDERS = [("ppdpp", "PPDPP"), ("epo", "EPO"), ("sotopia_tom", "Sotopia-ToM"),
           ("sotopia_omega", "SOTOPIA-Ω"), ("sotopia_rl", "Sotopia-RL"), ("dat", "DAT")]
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium"]
esc = html.escape


# ------------------------------------------------------------------ generated parts
def settings():
    tmp = tempfile.mkdtemp()
    out = []
    for n, (folder, name) in enumerate(FOLDERS, 1):
        out.append("\n## C.%d %s\n" % (n, name))
        seen = {}
        scripts = sorted(glob.glob(os.path.join(ROOT, folder, "step*.py")))
        scripts += glob.glob(os.path.join(ROOT, folder, "compare.py"))
        for script in scripts:
            js = os.path.join(tmp, "s.json")
            if os.path.exists(js):
                os.remove(js)
            subprocess.run([sys.executable, os.path.join(HERE, "dump_settings.py"), js, script],
                           cwd=ROOT, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            with open(js, encoding="utf-8") as f:
                groups = json.load(f)
            rows = []
            for g in groups:
                for r in g["rows"]:
                    d = r["default"]
                    d = " ".join(map(str, d)) if isinstance(d, list) else d
                    d = "(none)" if d in ("", None) else str(d)
                    text = r["help"]
                    # argparse's own placeholders
                    text = re.sub(r"%\(default\)\w", d, text)
                    if r["choices"] and not all(str(c) in text for c in r["choices"]):
                        text += " [%s]" % ", ".join(map(str, r["choices"]))
                    if seen.get(r["flag"]) == d:
                        continue
                    seen[r["flag"]] = d
                    rows.append("<tr><td><code>%s</code></td><td><code>%s</code></td><td>%s</td>"
                                "</tr>" % (esc(r["flag"]), esc(d), esc(text) or "–"))
            if rows:
                out.append("<h3 class='noidx'>%s</h3><table class='set'><thead><tr><th>setting"
                           "</th><th>default</th><th>meaning and source</th></tr></thead><tbody>"
                           "%s</tbody></table>\n" % (os.path.basename(script), "".join(rows)))
    return "\n".join(out)


def selftests():
    status, checks = [], []
    for n, (folder, name) in enumerate([("common", "Shared environment")] + FOLDERS[1:], 1):
        path = os.path.join(HERE, "generated", "selftests", folder + ".txt")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        total = re.search(r"(\d+) of (\d+) checks passed", text)
        status.append((name, total.group(0)))
        items = []
        for mark, line in re.findall(r"^(PASS|FAIL|SKIP)\s+(.*)$", text, re.M):
            line = re.split(r"\s{2}- ", line)[0]
            items.append("<li>%s%s</li>" % ("" if mark == "PASS" else "<b>%s</b> " % mark,
                                            esc(line)))
        checks.append("\n## D.%d %s: %s\n\n<ol class='checks'>%s</ol>\n"
                      % (n, name, total.group(0), "".join(items)))
    tiny = "passed, PyTorch code included, on a small random model (CPU)"
    smoke = {"Shared environment": "–", "Sotopia-ToM": "passed; there is no training code"}
    rows = ["| baseline | self-test | smoke test |", "|---|---|---|",
            "| PPDPP | uses the shared environment's | %s |" % tiny]
    rows += ["| %s | %s | %s |" % (a, b, smoke.get(a, tiny)) for a, b in status]
    return "\n".join(rows), "\n".join(checks)


PROMPTS = r'''
import json, sys
sys.path.insert(0, sys.argv[2]); sys.path.insert(1, sys.argv[1])
uid, folder = sys.argv[3], sys.argv[4]
out = {}
if folder == "ppdpp":
    from common import data, prompts, meeting
    from ppdpp import prompts as pp
    s = next(x for x in data.load_all() if x["uid"] == uid)
    chair = s["decision_maker"]
    other = s["interaction_config"]["turn_order"][1]
    name = {a["agent_id"]: a["name"] for a in s["agents"]}
    fid = next(f for f in sorted(meeting.required_reveals(s))
               if s["private_facts"][f]["owner"] != chair)
    who = s["private_facts"][fid]["owner"]
    tr = [{"t": 1, "speaker": chair, "name": name[chair], "is_chair": True, "kind": "say",
           "text": "Before I decide: what should I know that is not in the brief?", "reveal": []},
          {"t": 2, "speaker": who, "name": name[who], "is_chair": False, "kind": "say",
           "text": "There is one thing that bears on this.", "reveal": [fid]}]
    rev = {fid: 2}
    out["chair"] = prompts.chair_turn(s, {}, [])
    out["other"] = prompts.advisor_turn(s, other, {}, [tr[0]])
    out["settle"] = prompts.chair_settle(s, rev, tr)
    out["critic"] = pp.critic(s, tr)
    out["annotate"] = pp.annotate(s, tr, "%s, what exactly did the caller ask to change?" % name[who])
    out["scenario"] = {k: s[k] for k in ("content_checks", "provenance_checks")}
elif folder == "sotopia_omega":
    import data, omega_prompts as o
    s = next(x for x in data.load_all() if x["uid"] == uid)
    out["steps"] = o.NSI_STEPS
    out["intro"] = [o.NSI_SYSTEM, o.NSI_INTRO]
elif folder == "sotopia_rl":
    import data, rl_prompts as r
    s = next(x for x in data.load_all() if x["uid"] == uid)
    chair = s["decision_maker"]
    rec = {"transcript": [{"t": 1, "speaker": chair, "kind": "say", "reveal": [],
           "text": "Before I decide: what should I know that is not in the brief?"}]}
    out["judge"] = r.judge(s, rec)
print(json.dumps(out))
'''


def run_prompts(folder):
    r = subprocess.run([sys.executable, "-c", PROMPTS, ROOT, os.path.join(ROOT, folder), UID,
                        folder], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8",
                                PYTHONDONTWRITEBYTECODE="1"))
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads(r.stdout)


def box(messages):
    if isinstance(messages, str):
        messages = [{"role": "text", "content": messages}]
    return "".join("<div class='prompt'><span class='role'>%s</span><pre>%s</pre></div>"
                   % (esc(m["role"]), esc(m["content"])) for m in messages) + "\n"


def prompts():
    p, o, r = (run_prompts(f) for f in ("ppdpp", "sotopia_omega", "sotopia_rl"))
    # a tolerant number test spells out every accepted form: up to 4,000 characters
    def short(e, n=420):
        return e if len(e) <= n else "%s ... (%d more characters)" % (e[:n], len(e) - n)

    checks = "\n".join("%s  %s" % (k, short(e)) for g in p["scenario"].values()
                       for k, e in g.items())
    shared = [
        "## A.1 The chair's opening turn\n", "A chair-only baseline adds its instruction after "
        "\"It is your turn to speak.\"\n", box(p["chair"]),
        "## A.2 Another participant's turn\n", "Only this participant's own facts are shown, with "
        "their triggers and motives.\n", box(p["other"]),
        "## A.3 The settlement\n", "After a two-turn example written for this appendix.\n",
        box(p["settle"]),
        "## A.4 What scores it\n", "The scenario's checks. No participant ever sees them.\n",
        box(checks)]
    steps = "\n\n".join("%s\n%s" % ({"chair": "FOR THE CHAIR", "other": "FOR ANYONE ELSE"}[k],
                                    "\n".join("step%s. %s" % x for x in v.items()))
                        for k, v in o["steps"].items())
    added = [
        "## B.1 PPDPP: the critic\n", box(p["critic"]),
        "## B.2 PPDPP: the act annotator\n", box(p["annotate"]),
        "## B.3 SOTOPIA-Ω: the hidden thinking of NSI\n",
        "Sent after the participant's normal context; the reply is never shown to the meeting.\n",
        box([{"role": "system", "content": o["intro"][0]},
             {"role": "user (end)", "content": o["intro"][1] + "\n\n" + steps}]),
        "## B.4 Sotopia-RL: the relationship judge\n", box(r["judge"]),
        "## B.5 Texts adapted from the papers\n"]
    return "\n".join(shared), "\n".join(added)


SHARED = ("data.py", "verifier.py", "oracle.py", "metrics.py", "runlog.py", "llm.py",
          "mock_llm.py", "meeting.py", "info_metrics.py", "__init__.py")


def files():
    out = []
    for n, (folder, name) in enumerate([("common", "Shared environment")] + FOLDERS, 1):
        rows = []
        for path in sorted(glob.glob(os.path.join(ROOT, folder, "*.py"))):
            base = os.path.basename(path)
            if folder != "common" and base in SHARED or base == "__init__.py":
                continue
            with open(path, encoding="utf-8") as f:
                src = f.read()
            doc = (ast.get_docstring(ast.parse(src)) or "").split("\n\n")[0]
            doc = " ".join(doc.split())
            if len(doc) > 190:
                doc = doc[:190].rsplit(" ", 1)[0] + " …"
            rows.append("<tr><td><code>%s</code></td><td>%d</td><td>%s</td></tr>"
                        % (base, src.count("\n") + 1, esc(doc)))
        note = "" if folder in ("common", "ppdpp") else \
            "\n<p class='small'>Plus its own copy of the shared environment files.</p>\n"
        out.append("\n## E.%d %s: <code>%s/</code>\n\n<table class='files'><thead><tr><th>file"
                   "</th><th>lines</th><th>what</th></tr></thead><tbody>%s</tbody></table>\n%s"
                   % (n, name, folder, "".join(rows), note))
    return "\n".join(out)


# ------------------------------------------------------------------ markdown -> html
def flow(m):
    cells = []
    for line in m.group(1).strip().splitlines():
        kind, rest = line.split(":", 1)
        title, _, sub = rest.partition("::")
        cells.append("<div class='box %s'><b>%s</b><span>%s</span></div>"
                     % (kind.strip(), esc(title.strip()), esc(sub.strip())))
    return "\n<div class='flow'>%s</div>\n" % "<div class='arrow'>&#9654;</div>".join(cells)


def to_html(text):
    text = re.sub(r"```flow\n(.*?)```", flow, text, flags=re.S)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "codehilite", "sane_lists",
                                       "md_in_html"],
                           extension_configs={"codehilite": {"guess_lang": False}})
    out = md.convert(text)
    # a flag never breaks after its dashes, so a command copied from the PDF stays valid
    return re.sub(r"(<code.*?</code>)", lambda m: re.sub(
        r"(--[a-zA-Z][\w-]*)", r"<span class='flag'>\1</span>", m.group(1)), out, flags=re.S)


CSS = open(os.path.join(HERE, "style.css"), encoding="utf-8").read()


def document():
    shared, added = prompts()
    status, checks = selftests()
    fill = {"date": DATE, "uid": UID, "prompts": shared, "added_prompts": added,
            "settings": settings(), "status": status, "tests": checks, "files": files()}
    body, toc, n = [], [], 0
    for path in sorted(glob.glob(os.path.join(HERE, "chapters", "*.md"))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for k, v in fill.items():
            text = text.replace("{{%s}}" % k, v)
        page = to_html(text)

        def mark(m):
            nonlocal n
            level, attrs, title = int(m.group(1)), m.group(2), m.group(3)
            if "noidx" in attrs:
                return m.group(0)
            n += 1
            toc.append((level, "h%d" % n, re.sub(r"<.*?>", "", title)))
            return "<h%d id='h%d'%s>%s</h%d>" % (level, n, attrs, title, level)
        body.append(re.sub(r"<h([12])([^>]*)>(.*?)</h\1>", mark, page, flags=re.S))
    return "\n".join(body), toc


def page_html(body, toc, pages):
    rows = []
    for level, hid, title in toc:
        rows.append("<a class='t%d' href='#%s'><span>%s</span><i></i><em>%s</em></a>"
                    % (level, hid, title, pages.get(hid, "")))
    cover = ("<section class='cover'><p class='kicker'>CSA experiments · new_baselines/</p>"
             "<h1 class='noidx'>Six baselines on the new CSA dataset</h1>"
             "<p class='sub'>Step-by-step implementation of PPDPP, EPO, Sotopia-ToM, "
             "SOTOPIA-Ω, Sotopia-RL and DAT</p><p class='date'>%s</p>"
             "<p class='state'>Implementation document. No baseline has been run with Qwen3-8B "
             "yet, so it contains no results.</p></section>" % DATE)
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Six baselines "
            "on the new CSA dataset</title><style>%s</style></head><body>%s<section class='toc'>"
            "<h1 class='noidx tochead'>Contents</h1>%s</section>%s</body></html>"
            % (CSS, cover, "".join(rows), body))


def render(text, pdf):
    browser = next(b for b in BROWSERS if os.path.exists(b))
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "doc.html")
    with open(src, "w", encoding="utf-8") as f:
        f.write(text)
    if os.path.exists(pdf):
        os.remove(pdf)
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--generate-pdf-document-outline", "--user-data-dir=" + os.path.join(tmp, "p"),
                    "--print-to-pdf=" + pdf, "file:///" + src.replace("\\", "/")],
                   capture_output=True, timeout=300)
    if not os.path.exists(pdf):
        raise SystemExit("the browser produced no PDF")


def heading_pages(pdf):
    """heading id -> printed page number, from the PDF's named destinations."""
    reader = PdfReader(pdf)
    out = {}
    for name, dest in reader.named_destinations.items():
        out[name.lstrip("/")] = reader.get_destination_page_number(dest) + 1
    return out, len(reader.pages)


def main():
    body, toc = document()
    draft = os.path.join(tempfile.mkdtemp(), "draft.pdf")
    render(page_html(body, toc, {}), draft)
    pages, n1 = heading_pages(draft)
    missing = [t for t in toc if t[1] not in pages]
    if missing:
        raise SystemExit("no page found for %s" % missing[:5])
    render(page_html(body, toc, pages), draft)
    again, n2 = heading_pages(draft)
    if again != pages:
        raise SystemExit("page numbers moved between the two passes")
    writer = PdfWriter(clone_from=draft)
    writer.add_metadata({"/Title": "Six baselines on the new CSA dataset: implementation",
                         "/Subject": "PPDPP, EPO, Sotopia-ToM, SOTOPIA-Omega, Sotopia-RL, "
                                     "DAT"})
    writer.write(OUT)
    print("%s: %d pages" % (OUT, n2))


if __name__ == "__main__":
    main()
