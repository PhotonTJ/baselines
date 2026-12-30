"""Scores a settlement against a scenario's own executable checks.

This is the same grading rule the main method's environment uses (closedSource/*/env.py,
TerminalVerifier), re-typed here so the baselines do not import from that tree:

  * a check is a Python expression shipped with the dataset. It is parsed, every node is
    tested against a whitelist, and only then evaluated with no builtins beyond
    any / all / len / sum. Nothing else in the dataset is ever executed.
  * CONTENT checks read the settlement only (`revealed` is empty for them).
  * PROVENANCE checks also read `revealed` - the set of facts that were put on the public
    record during the meeting, as tracked by the environment. What the settlement CLAIMS
    was revealed is ignored.
  * a check that raises (missing key, wrong type) simply fails.
  * no settlement -> every check fails.
"""
import ast
import functools

ALLOWED_NAMES = {"decisions", "credited_facts", "commitments",
                 "justification_fact_ids", "revealed"}
ALLOWED_BUILTINS = {"any": any, "all": all, "len": len, "sum": sum}
ALLOWED_METHODS = {"values", "keys", "items", "get"}
ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare,
    ast.In, ast.NotIn, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Call, ast.Attribute, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.GeneratorExp, ast.ListComp, ast.comprehension, ast.List, ast.Tuple,
    ast.Subscript)


@functools.lru_cache(maxsize=64)
def validate_check(expr):
    """Raise ValueError unless `expr` uses only whitelisted syntax, names and methods."""
    tree = ast.parse(expr, mode="eval")
    nodes = list(ast.walk(tree))
    bound = set()
    for node in nodes:
        if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
            for gen in node.generators:
                bound |= {n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
    method_calls = {node.func for node in nodes
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ALLOWED_METHODS}
    for node in nodes:
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError("disallowed syntax %s in %r" % (type(node).__name__, expr))
        if isinstance(node, ast.Name) and node.id not in (
                ALLOWED_NAMES | bound | set(ALLOWED_BUILTINS)):
            raise ValueError("disallowed name %r in %r" % (node.id, expr))
        if isinstance(node, ast.Attribute) and node not in method_calls:
            raise ValueError("disallowed attribute .%s in %r" % (node.attr, expr))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id not in ALLOWED_BUILTINS:
            raise ValueError("disallowed call %s() in %r" % (node.func.id, expr))
    return tree


@functools.lru_cache(maxsize=None)
def _compiled(expr):
    return compile(validate_check(expr), "<check>", "eval")


def eval_check(expr, settlement, revealed):
    namespace = {
        "decisions": settlement.get("decisions") or {},
        "credited_facts": settlement.get("credited_facts") or [],
        "commitments": settlement.get("commitments") or [],
        "justification_fact_ids": settlement.get("justification_fact_ids") or [],
        "revealed": revealed,
    }
    try:
        return bool(eval(_compiled(expr), {"__builtins__": ALLOWED_BUILTINS}, namespace))
    except ValueError:
        raise                      # a check outside the whitelist is a dataset problem
    except Exception:
        return False               # a malformed settlement fails the check, nothing more


def score(scenario, settlement, revealed):
    """Grade one finished meeting. `settlement` is a dict or None; `revealed` is the set
    of fact ids on the public record."""
    settled = isinstance(settlement, dict) and bool(settlement)
    s = settlement if settled else {}
    content = {cid: settled and eval_check(expr, s, [])
               for cid, expr in scenario["content_checks"].items()}
    prov = {pid: settled and eval_check(expr, s, sorted(revealed))
            for pid, expr in scenario["provenance_checks"].items()}
    n_content, n_prov = sum(content.values()), sum(prov.values())
    total = len(content) + len(prov)
    return {
        "settled": int(settled),
        "content_results": content,
        "provenance_results": prov,
        "content_passed": n_content, "content_total": len(content),
        "prov_passed": n_prov, "prov_total": len(prov),
        "checks_passed": n_content + n_prov, "checks_total": total,
        "checks_frac": round((n_content + n_prov) / total, 4) if total else 0.0,
        "success": int(settled and n_content + n_prov == total),
    }
