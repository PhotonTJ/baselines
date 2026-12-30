"""Builds, for one scenario, a settlement and a set of revealed facts that pass every check.

Nothing here is ever shown to a model. It exists for three reasons:
  * the audit uses it to prove every scenario is solvable (an unsolvable one caps the
    score of every method and has to be known before a table is read),
  * the selftest uses it to prove the verifier gives 100% to a correct answer,
  * the smoke test uses it as a scripted "perfect" meeting.

The checks are boolean expressions over substring tests, character tests ("the value starts
with 0, 8, :, 3, 0 and no digit follows") and counts ("at least 2 of these 3"). A satisfying
answer is found by search: `_ways` walks an expression and yields, lazily, every set of
things to write that should make it true - an `or`, a list of accepted wordings and a count
each give several. The first one that really passes, together with the checks already
handled, is kept. "Must NOT contain" is never constructed, only tested: every candidate is
evaluated by verifier.py itself, so an answer returned without problems is a proven one.
"""
import ast
import copy
import itertools

from common import verifier

MAX_TRIES = 4000                # candidates tried per check before giving up
JOINERS = (" ", ", ")           # some checks test the exact length of a list of names
LISTS = ("revealed", "justification_fact_ids", "credited_facts")


class _Unreadable(Exception):
    pass


# A state is (todo, n): `todo` is a tuple of things to write, n the number of commitments.
#   ("has", slot, text)   ("at", slot, position, character)   ("is", slot, text)
#   ("put", list name, fact id)
# A slot is ("decision", key) or ("commitment", number, field).

def _value(node, env):
    """What an expression stands for: ("const", x) | ("text", slot) | ("char", slot, i) |
    ("len", value) | ("many", [values]) | ("commitment", number) | ("list", name)."""
    if isinstance(node, ast.Constant):
        return ("const", node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        return ("list", node.id)
    if isinstance(node, (ast.Tuple, ast.List)):
        return ("many", [_value(e, env) for e in node.elts])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == "get" and node.args:
        base, key = _value(node.func.value, env), _value(node.args[0], env)
        if key[0] == "const" and base == ("list", "decisions"):
            return ("text", ("decision", key[1]))
        if key[0] == "const" and base[0] == "commitment":
            return ("text", ("commitment", base[1], key[1]))
    if isinstance(node, ast.Subscript):
        base, key = _value(node.value, env), _value(node.slice, env)
        if key[0] == "const" and base == ("list", "decisions"):
            return ("text", ("decision", key[1]))
        if key[0] == "const" and base[0] == "commitment":
            return ("text", ("commitment", base[1], key[1]))
        if key[0] == "const" and base[0] == "text":
            return ("char", base[1], key[1])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "len" and len(node.args) == 1:
        return ("len", _value(node.args[0], env))
    raise _Unreadable(ast.unparse(node)[:120])


def _all_of(nodes, env, state):
    """Every way to make all of `nodes` true. nodes: [(node, env)] when env is None."""
    if not nodes:
        yield state
        return
    node, scope = nodes[0] if env is None else (nodes[0], env)
    for got in _ways(node, scope, state):
        yield from _all_of(nodes[1:], env, got)


def _bindings(gen, env, state):
    """(environment, conditions, state) for every element a generator can range over."""
    def go(rest, scope, conds, st):
        if not rest:
            yield scope, conds, st
            return
        comp = rest[0]
        if not isinstance(comp.target, ast.Name):
            raise _Unreadable(ast.unparse(comp.target))
        source = _value(comp.iter, scope)
        if source == ("list", "commitments"):       # write a new one for this check
            items = [(("commitment", st[1]), (st[0], st[1] + 1))]
        elif source[0] == "many":
            items = [(v, st) for v in source[1]]
        else:
            raise _Unreadable(ast.unparse(comp.iter)[:120])
        for value, after in items:
            inner = dict(scope, **{comp.target.id: value})
            yield from go(rest[1:], inner, conds + [(c, inner) for c in comp.ifs], after)
    yield from go(gen.generators, env, [], state)


def _prefer_detail(options):
    """Where a commitment's target and detail both count, write into the detail."""
    def is_target(option):
        return any(v == ("const", "target") or (
            v[0] == "text" and v[1][0] == "commitment" and v[1][2] == "target")
            for v in option[0].values())
    return sorted(options, key=is_target)


def _is_call(node, name):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
        and node.func.id == name and len(node.args) == 1


def _terms(node, env, state):
    """The [(node, env)] that a sum(...) counts."""
    arg = node.args[0]
    if isinstance(arg, (ast.List, ast.Tuple)):
        return [(e, env) for e in arg.elts]
    if isinstance(arg, (ast.GeneratorExp, ast.ListComp)):
        out = []
        for scope, conds, st in _bindings(arg, env, state):
            if conds or st is not state:
                raise _Unreadable(ast.unparse(node)[:120])
            out.append((arg.elt, scope))
        return out
    raise _Unreadable(ast.unparse(node)[:120])


def _ways(node, env, state):
    """Yield every state that should make `node` true, the plainest first."""
    todo, n = state
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            yield from _all_of(node.values, env, state)
        else:
            for child in node.values:
                yield from _ways(child, env, state)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield state                     # tested by the verifier, never constructed
        return
    if _is_call(node, "any") and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
        gen = node.args[0]
        for scope, conds, st in _prefer_detail(list(_bindings(gen, env, state))):
            yield from _all_of(conds + [(gen.elt, scope)], None, st)
        return
    if _is_call(node, "all") and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
        gen = node.args[0]
        if _is_name(gen.generators[0].iter, "commitments"):
            yield state                 # a condition on every commitment: tested only
            return
        every = [(gen.elt, scope) for scope, _, _ in _bindings(gen, env, state)]
        yield from _all_of(every, None, state)
        return
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        yield from _compare(node, env, state)
        return
    raise _Unreadable(ast.unparse(node)[:120])


def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def _compare(node, env, state):
    todo, n = state
    op, left, right = node.ops[0], node.left, node.comparators[0]
    if _is_call(left, "sum") and isinstance(op, (ast.GtE, ast.Eq)) \
            and isinstance(right, ast.Constant):
        terms = _terms(left, env, state)
        for chosen in itertools.combinations(terms, right.value):
            yield from _all_of(list(chosen), None, state)
        return
    if isinstance(op, (ast.NotIn, ast.NotEq)):
        yield state
        return
    a, b = _value(left, env), _value(right, env)
    if a[0] == "len" or b[0] == "len":
        yield state                     # a length: tested only
        return
    if isinstance(op, ast.In):
        if a[0] == "const" and b[0] == "text":
            yield todo + (("has", b[1], a[1]),), n
            return
        if a[0] == "const" and b[0] == "list" and b[1] in LISTS:
            yield todo + (("put", b[1], a[1]),), n
            return
        if a[0] == "text" and b[0] == "many":
            for v in b[1]:
                yield todo + (("is", a[1], v[1]),), n
            return
    if isinstance(op, ast.Eq):
        if b[0] != "const":
            a, b = b, a
        if a[0] == "text" and b[0] == "const":
            yield todo + (("is", a[1], b[1]),), n
            return
        if a[0] == "char" and b[0] == "const":
            yield todo + (("at", a[1], a[2], b[1]),), n
            return
    raise _Unreadable(ast.unparse(node)[:120])


def _write(state, joiner):
    """The settlement and the revealed set a state describes."""
    todo, n = state
    slots, lists = {}, {name: [] for name in LISTS}
    for item in todo:
        if item[0] == "put":
            if item[2] not in lists[item[1]]:
                lists[item[1]].append(item[2])
            continue
        slots.setdefault(item[1], []).append(item)
    decisions, commitments = {}, [{} for _ in range(n)]
    for slot, items in slots.items():
        exact = [i[2] for i in items if i[0] == "is"]
        chars = {i[2]: i[3] for i in items if i[0] == "at"}
        text = "".join(chars.get(k, " ") for k in range(max(chars) + 1)) if chars else ""
        for i in items:
            if i[0] == "has" and i[2] not in text:
                text += (joiner if text else "") + i[2]
        if exact:
            text = exact[0]
        if slot[0] == "decision":
            decisions[slot[1]] = text
        else:
            commitments[slot[1]][slot[2]] = text
    revealed = set(lists["revealed"])
    return {"decisions": decisions, "commitments": commitments,
            "credited_facts": lists["credited_facts"],
            "justification_fact_ids": lists["justification_fact_ids"],
            "revealed": sorted(revealed)}, revealed


def _passes(checks, state, joiner):
    settlement, revealed = _write(state, joiner)
    return all(verifier.eval_check(expr, settlement, sorted(revealed) if prov else [])
               for expr, prov in checks)


def _search(checks, joiner):
    """One check after the other, each kept consistent with the ones before.
    -> (state, {position of a check: why it could not be satisfied})"""
    state, handled, failed = ((), 0), [], {}
    for k, (expr, prov) in enumerate(checks):
        found = None
        try:
            ways = _ways(verifier.validate_check(expr).body, {}, state)
            for candidate in itertools.islice(ways, MAX_TRIES):
                # this check first: it is the one most likely to fail
                if _passes([(expr, prov)], candidate, joiner) \
                        and _passes(handled, candidate, joiner):
                    found = candidate
                    break
            why = "no answer found"
        except (_Unreadable, ValueError) as e:
            why = "cannot read it (%s)" % e
        if found is None:
            failed[k] = why
        else:
            state = found
            handled.append((expr, prov))
    return state, failed


_SOLVED = {}


def solve(scenario):
    """-> (settlement, revealed_set, problems). `problems` lists every check no answer was
    found for; empty means the scenario is provably solvable. Remembered per scenario: the
    self-tests and the scripted model ask for the same answer many times."""
    names = list(scenario["content_checks"]) + list(scenario["provenance_checks"])
    checks = [(e, False) for e in scenario["content_checks"].values()] \
        + [(e, True) for e in scenario["provenance_checks"].values()]
    key = tuple(checks)
    if key not in _SOLVED:
        best = None
        for joiner in JOINERS:
            # a check that says what a field must NOT hold can come before the one that
            # fills the field, so a failed order is retried with the failed checks first
            order = list(range(len(checks)))
            for _ in range(3):
                state, failed = _search([checks[i] for i in order], joiner)
                if best is None or len(failed) < len(best[1]):
                    best = (_write(state, joiner), {order[k]: w for k, w in failed.items()})
                if not failed:
                    break
                order = [order[k] for k in failed] + \
                    [i for k, i in enumerate(order) if k not in failed]
            if not best[1]:
                break
        (settlement, revealed), failed = best
        _SOLVED[key] = (settlement, revealed,
                        ["%s: %s" % (names[i], failed[i]) for i in sorted(failed)])
    return copy.deepcopy(_SOLVED[key])
