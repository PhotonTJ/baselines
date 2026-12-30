"""Run one step script far enough to build its parser, and print its settings as JSON."""
import argparse
import json
import runpy
import sys

out, script = sys.argv[1], sys.argv[2]
result = {}


def fake(self, args=None, namespace=None):
    groups = []
    for g in self._action_groups:
        rows = []
        for a in g._group_actions:
            if isinstance(a, argparse._HelpAction) or not a.option_strings:
                continue
            flag = isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction))
            rows.append({"flag": a.option_strings[-1],
                         "default": "off" if flag else a.default,
                         "choices": list(a.choices) if a.choices else None,
                         "help": " ".join((a.help or "").replace("%%", "%").split())})
        if rows:
            groups.append({"group": g.title, "rows": rows})
    result["groups"] = groups
    with open(out, "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=1, default=str)
    raise SystemExit(0)


argparse.ArgumentParser.parse_args = fake
sys.argv = [script]
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
