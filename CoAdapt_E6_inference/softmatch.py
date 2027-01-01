"""softmatch.py - soft answer matching for the content checks.

The dataset's content checks compare settlement strings with quoted literals:

    'Monday' in decisions.get('purchase_date', '')          (47.6k of these)
    decisions.get('start_time', '') == '17:30'               (676)
    '1200' not in decisions.get('rent', '')                  (248)

Exact string tests fail paraphrases: '4pm today' vs 'today 4pm'. This module rewrites each
comparison between a quoted literal and a value so that, WHEN THE VALUE IS A STRING, it
passes on the first of three tests that succeeds:

    1. exact      'lit' in s : lit.casefold() in s.casefold()
                  s == 'lit' : norm(s) == norm(lit)
    2. tokens     the literal's words, in any order, are all in the value (`in`) or are
                  exactly the value's words (`==`). Words are compared after: case and
                  punctuation dropped, '4pm' -> '4' 'pm', '$9,000' -> '9000', '09' -> '9',
                  a few function words dropped (the, of, at, ...), a light stem
                  (weeks -> week, working -> work, approved -> approv), and hyphens tried
                  both split and joined (drive-train ~ drivetrain, two-week ~ two weeks).
                  So '4pm today' == 'today at 4 pm'.
    3. model      E2: EmbeddingGemma cosine (config.MATCH.SCORER), for `in` the best of the
                  whole value and its clauses (GemmaScorer). E1: BERTScore recall(lit -> s)
                  for `in`, F1 for `==`. Either way >= config.MATCH.THRESHOLD, and only
                  when BOTH guards hold:
                    - every number in the literal is in the value (NUMBERS_MUST_MATCH);
                    - at least BERT_MIN_MISSING (2) of the literal's words are missing from
                      the value. When only one word differs, that word IS the answer
                      (Monday/Friday, Room B/Room C, full/partial refund,
                      increase/decrease) and BERTScore scores those swaps 0.79-0.92, above
                      real paraphrases. So single-word literals (78% of the soft-graded
                      literals) are never decided by BERTScore.

Measured on roberta-large with rescaling (2026-12-07, 30 hand-made pairs): BERTScore alone
at 0.75 got 16 of 30 wrong, in both directions ('today 4pm' vs '4pm today' = 0.69, below the
threshold; 'Room C' vs 'Room B' = 0.92, above it). Tests 1-2 are deterministic and carry
almost every real paraphrase; BERTScore is kept for multi-word rewordings.

Untouched, and therefore exact:
  * a literal compared with a list or anything else that is not a string. Provenance checks
    ('PF2' in revealed, 'PF4' in justification_fact_ids) stay exact by this rule.
  * `not in` and `!=`, unless MATCH.SOFT_NEGATIONS.
  * every comparison without a quoted string literal on one side.

Grading is done for a whole batch of episodes at once (grade_batch). Checks are evaluated,
the (literal, value) pairs that need a BERTScore are collected, scored in one batched call,
and the checks are evaluated again until no new pair appears. A pair needed only behind a
short-circuit (`a and b`) is therefore scored only once `a` has passed. Results are cached.

The scorer is pluggable (set_scorer) so check.py can test all of this without torch.
"""

from __future__ import annotations

import ast
import functools
import re

import config

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_EDGE = " \t\n.,;:!?\"'`()[]{}"


def numbers(s):
    """Numbers in a string, commas dropped: '$9,000 by 15:00' -> {'9000', '15', '00'}."""
    return {m.group(0).replace(",", "") for m in _NUM.finditer(s or "")}


def norm(s):
    """Case, inner whitespace and surrounding punctuation ignored."""
    return " ".join(str(s).casefold().split()).strip(_EDGE)


# Function words dropped before the word comparison. Single letters are NOT dropped: they
# are often identifiers ('Vendor A', 'Room B').
STOPWORDS = frozenset("the an of at on by for to and with in from".split())
_TOK = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_SUFFIXES = ("ingly", "edly", "ing", "ies", "ly", "ed", "es", "s")


def _stem(w):
    """Light suffix stripping, then a trailing 'e' (approve / approved -> approv)."""
    if w.isdigit() or len(w) <= 4:
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not (suf == "s" and w.endswith("ss")):
            w = w[:-len(suf)] + ("y" if suf == "ies" else "")
            break
    return w[:-1] if w.endswith("e") and len(w) > 4 else w


def _word(t):
    if not t[0].isdigit():
        return _stem(t)
    if "." in t:
        return t
    return t.lstrip("0") or "0"                                 # '09' -> '9'


def words(s, join_hyphens=False):
    """The comparison words of a string (see the module docstring, test 2)."""
    s = re.sub(r"(?<=\d),(?=\d)", "", str(s).casefold())
    if join_hyphens:
        s = s.replace("-", "")
    return frozenset(_word(t) for t in _TOK.findall(s) if t not in STOPWORDS)


def word_match(lit, val, eq):
    """Test 2: the literal's words all in the value (eq: exactly the value's words)."""
    if not config.MATCH.WORD_MATCH:
        return False
    for join in (False, True):
        L, V = words(lit, join), words(val, join)
        if L and (L == V if eq else L <= V):
            return True
    return False


def missing_words(lit, val):
    """How many of the literal's words the value lacks (the fewer of the two hyphen forms)."""
    return min(len(words(lit, j) - words(val, j)) for j in (False, True))


# ============================================================
# REWRITING A CHECK
# ============================================================

SOFT_IN = "__soft_in"
SOFT_EQ = "__soft_eq"


def _is_lit(n):
    return isinstance(n, ast.Constant) and isinstance(n.value, str)


def _call(name, *args):
    return ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=list(args), keywords=[])


class _Soften(ast.NodeTransformer):
    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) != 1:
            return node
        op, left, right = node.ops[0], node.left, node.comparators[0]
        neg = isinstance(op, (ast.NotIn, ast.NotEq))
        if neg and not config.MATCH.SOFT_NEGATIONS:
            return node
        if isinstance(op, (ast.In, ast.NotIn)) and _is_lit(left):
            new = _call(SOFT_IN, left, right)
        elif isinstance(op, (ast.Eq, ast.NotEq)) and _is_lit(left) != _is_lit(right):
            lit, val = (left, right) if _is_lit(left) else (right, left)
            new = _call(SOFT_EQ, val, lit)
        else:
            return node
        if neg:
            new = ast.UnaryOp(op=ast.Not(), operand=new)
        return ast.copy_location(new, node)


@functools.lru_cache(maxsize=16384)
def soft_code(check_str, validated_tree_fn):
    """Compiled soft version of a check. `validated_tree_fn` is env.validate_check, so the
    original expression passes the same whitelist as the strict path before it is rewritten."""
    tree = validated_tree_fn(check_str)
    tree = ast.fix_missing_locations(_Soften().visit(tree))
    return compile(tree, "<soft-check>", "eval")


def literals(check_str):
    """Every quoted literal the soft path may score (for the preflight and check.py)."""
    out = []
    for n in ast.walk(ast.parse(check_str, mode="eval")):
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            for side in (n.left, n.comparators[0]):
                if _is_lit(side):
                    out.append(side.value)
    return out


# ============================================================
# THE MATCHER
# ============================================================

class Matcher:
    """Holds the score cache and the pairs still waiting for a score."""

    def __init__(self):
        self.cache = {}             # (literal, value) -> (P, R, F)
        self.pending = set()
        self.scored = 0             # pairs ever sent to the scorer
        self.bert_on = True         # E2: off for the "no-BERT" grade (exact + word test only)

    # ---- what the rewritten checks call ----

    def soft_in(self, lit, val):
        if not isinstance(val, str):
            return lit in val
        if lit.casefold() in val.casefold():
            return True
        if config.MATCH.SOFT and word_match(lit, val, eq=False):
            return True
        return self._soft(lit, val, recall=True)

    def soft_eq(self, val, lit):
        if not isinstance(val, str):
            return val == lit
        if norm(val) == norm(lit):
            return True
        if config.MATCH.SOFT and word_match(lit, val, eq=True):
            return True
        return self._soft(lit, val, recall=False)

    def _soft(self, lit, val, recall):
        """Test 3, BERTScore, behind its two guards."""
        m = config.MATCH
        if not self.bert_on or not m.SOFT or not m.BERT or not lit.strip() or not val.strip():
            return False
        if m.NUMBERS_MUST_MATCH and not numbers(lit) <= numbers(val):
            return False
        if missing_words(lit, val) < m.BERT_MIN_MISSING:
            return False
        key = (lit, val)
        got = self.cache.get(key)
        if got is None:
            self.pending.add(key)
            return False            # decided in a later pass, once the pair is scored
        return (got[1] if recall else got[2]) >= config.MATCH.THRESHOLD

    # ---- scoring ----

    def flush(self):
        if not self.pending:
            return 0
        pairs = sorted(self.pending)
        self.pending.clear()
        if len(self.cache) + len(pairs) > config.MATCH.CACHE_MAX:
            self.cache.clear()
        self.cache.update(zip(pairs, _scorer()(pairs)))
        self.scored += len(pairs)
        return len(pairs)

    def score(self, lit, val):
        """(P, R, F) for one pair, scoring it now if needed. For the preflight."""
        key = (lit, val)
        if key not in self.cache:
            self.cache[key] = _scorer()([key])[0]
        return self.cache[key]

    def namespace(self):
        return {SOFT_IN: self.soft_in, SOFT_EQ: self.soft_eq}


MATCHER = Matcher()


# ============================================================
# SCORER
# ============================================================

_SCORER = None


# Clause breaks: , ; ( ) [ ] and ': ' ' / ' ' - ' and/or/but/then/with between spaces.
# Not a comma or colon inside a number ('$9,000', '15:00').
_CLAUSE = re.compile(r"(?<!\d),|,(?!\d)|[;()\[\]]|:\s+|\s+[/-]\s+"
                     r"|\s+(?:and|or|but|then|with)\s+", re.I)


def clauses(val):
    """The value and its clauses, for `in` with an embedding scorer: a whole-string cosine
    drops when the literal is one part of a longer value ('Halvorsen Drivetrain' in
    'Halvorsen Drivetrain, delivery Friday 15:00'), so R is the best of these."""
    parts = [p.strip(_EDGE) for p in _CLAUSE.split(val)]
    out = [val]
    for p in parts:
        if p and p not in out:
            out.append(p)
    return out


class GemmaScorer:
    """google/embeddinggemma-300m via transformers alone (no sentence-transformers): encoder
    -> mean pooling -> the Dense layers listed in modules.json -> L2 normalise, every text
    prefixed with the model's STS prompt. float32: the model does not support float16.
    Called with (literal, value) pairs; returns (P, R, F) as cosines:
        P = F = cos(literal, whole value)          (`==` uses F)
        R     = max cos(literal, value or one of its clauses)   (`in` uses R)
    The same pipeline as ../MATCH_MODELS/compare.py, which gave the numbers in config.MATCH."""

    def __init__(self, device):
        import json
        import os
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer
        m = config.MATCH
        print("[softmatch] loading {} (cosine >= {}) -> {}".format(
            m.MODEL, m.THRESHOLD, device), flush=True)
        root = snapshot_download(m.MODEL)
        j = lambda *p: json.load(open(os.path.join(root, *p), encoding="utf-8"))  # noqa: E731
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(root)
        self.enc = AutoModel.from_pretrained(root, torch_dtype=torch.float32).to(device).eval()
        mods = j("modules.json")
        pool = next((j(x["path"], "config.json") for x in mods
                     if x["type"].endswith("Pooling")), {})
        assert pool.get("pooling_mode_mean_tokens", True), "expected mean pooling: {}".format(pool)
        self.dense = []
        for x in mods:
            if x["type"].endswith("Dense"):
                cfg = j(x["path"], "config.json")
                w = load_file(os.path.join(root, x["path"], "model.safetensors"))
                lin = torch.nn.Linear(cfg["in_features"], cfg["out_features"],
                                      bias=cfg.get("bias", True))
                lin.load_state_dict({k.replace("linear.", ""): v for k, v in w.items()})
                act = cfg.get("activation_function", "torch.nn.modules.linear.Identity")
                assert act.endswith("Identity"), "unexpected activation " + act
                self.dense.append(lin.to(device).eval())
        assert self.dense, "no Dense layers in modules.json"
        prompts = j("config_sentence_transformers.json").get("prompts", {})
        assert m.PROMPT in prompts, "prompt {} not in {}".format(m.PROMPT, sorted(prompts))
        self.prefix = prompts[m.PROMPT]

    def embed(self, texts):
        torch = self.torch
        out = []
        for i in range(0, len(texts), config.MATCH.BATCH):
            e = self.tok([self.prefix + t for t in texts[i:i + config.MATCH.BATCH]],
                         padding=True, truncation=True, max_length=config.MATCH.MAX_LEN,
                         return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.enc(**e).last_hidden_state
                mask = e["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * mask).sum(1) / mask.sum(1)
                for lin in self.dense:
                    v = lin(v)
                out.append(torch.nn.functional.normalize(v, dim=-1).float().cpu())
        return dict(zip(texts, torch.cat(out))) if out else {}

    def __call__(self, pairs):
        texts = set()
        for lit, val in pairs:
            texts.add(lit)
            texts.update(clauses(val))
        vec = self.embed(sorted(texts))
        res = []
        for lit, val in pairs:
            a = vec[lit]
            whole = float(a @ vec[val])
            best = max(float(a @ vec[c]) for c in clauses(val))
            res.append((whole, best, whole))
        return res


class BertScorer:
    """bert_score.BERTScorer, loaded once. Called with (literal, value) pairs; the literal
    is the reference and the value the candidate, so R = how much of the literal the value
    covers."""

    def __init__(self, device):
        from bert_score import BERTScorer
        m = config.MATCH
        print("[softmatch] loading BERTScore {} (rescale={}) -> {}".format(
            m.MODEL, m.RESCALE, device), flush=True)
        self.s = BERTScorer(model_type=m.MODEL, lang=m.LANG,
                            rescale_with_baseline=m.RESCALE, device=device,
                            batch_size=m.BATCH)

    def __call__(self, pairs):
        refs = [p[0] for p in pairs]
        cands = [p[1] for p in pairs]
        P, R, F = self.s.score(cands, refs, verbose=False)
        return list(zip(P.tolist(), R.tolist(), F.tolist()))


def set_scorer(fn):
    """Replace the scorer: fn(list of (literal, value)) -> list of (P, R, F)."""
    global _SCORER
    _SCORER = fn
    MATCHER.cache.clear()


def _scorer():
    global _SCORER
    if _SCORER is None:
        dev = config.MATCH.DEVICE or config.ROUTER.DEVICE or config.device()
        _SCORER = (GemmaScorer if config.MATCH.SCORER == "embeddinggemma" else BertScorer)(dev)
    return _SCORER


# Pairs the preflight scores and prints, so the threshold can be eyeballed on the real
# scorer before a long run. (literal, value, kind, expected)
# The first five pass by the word test; the near misses must fail on every test.
# EmbeddingGemma (PARAM, 2026-12-11, whole-string cosine = the F column): today 4pm 0.994,
# today at 4 pm 0.965, refurbished 0.986, Halvorsen 0.880, two weeks 0.979, Friday 0.699,
# Room C 0.777, partial refund 0.780, decrease 0.702, reject 0.709, $8,000 0.816,
# 5:30 pm 0.784. (BERTScore, E1, laptop 2026-12-07: today 4pm 0.69, Room C 0.92, Friday
# 0.86, partial refund 0.79, $8,000 0.97.)
CALIBRATION = [
    ("4pm today", "today 4pm", "eq", True),
    ("4pm today", "today at 4 pm", "eq", True),
    ("refurbished exchange assembly", "an exchange assembly, refurbished", "in", True),
    ("Halvorsen Drivetrain", "Halvorsen Drive-train Ltd", "in", True),
    ("two-week extension", "an extension of two weeks", "in", True),
    ("Monday", "Friday", "in", False),
    ("Room B", "Room C", "in", False),
    ("full refund", "partial refund", "in", False),
    ("increase the budget", "decrease the budget", "in", False),
    ("approve the loan", "reject the loan", "eq", False),
    ("$9,000", "$8,000", "in", False),
    ("17:30", "5:30 pm", "eq", False),
]
