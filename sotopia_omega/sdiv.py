"""S_div, the paper's action-diversity score (Eq. 2; decision O14).

    S_div = ( (1 / (n - 1)) * sum over i != j of [ 1 - sim(a_i, a_j) ** alpha ] ) ** alpha

read as the paper describes it in B.4.1 ("for each dialogue, we calculate the similarity
between each action and all other actions and take the average"):

    d_i   = mean over j != i of ( 1 - sim(a_i, a_j) ** alpha )
    S_div = ( mean over i of d_i ) ** alpha            alpha = 10 (paper)

sim is the cosine similarity of sentence embeddings (paper: all-MiniLM-L6-v2), clipped to
[0, 1]; the action's text only, without the speaker's name. 1 = every action differs from
every other; near 0 = the same thing said again and again ("parroting").

WHAT IT IS COMPUTED OVER. The paper scores one agent's actions in a 20-turn dialogue. In
a CSA meeting a participant speaks once or twice, so two numbers are reported:

    meeting       over all spoken turns of the meeting, whoever said them
    participant   over one participant's own spoken turns, averaged over the participants
                  who spoke at least twice (None when nobody did)

S_rel (goal relevance) needs a GPT-4 judge per meeting and is not computed.

--sdiv auto     MiniLM when the sentence-transformers package is installed, else the score
                is left out (None) and the log says so
--sdiv minilm   MiniLM, and an error if it is not installed
--sdiv bow      cosine of word-count vectors. No model; for tests, NOT the paper's metric
--sdiv off
"""
import collections
import math
import re

import localmodel

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class BagOfWords:
    name = "bag of words (not the paper's embedding)"

    def similarity(self, texts):
        bags = [collections.Counter(re.findall(r"[a-z0-9']+", t.lower())) for t in texts]
        norms = [math.sqrt(sum(v * v for v in b.values())) for b in bags]
        n = len(texts)
        return [[(sum(bags[i][w] * bags[j][w] for w in bags[i]) / (norms[i] * norms[j]))
                 if norms[i] and norms[j] else 0.0 for j in range(n)] for i in range(n)]


class MiniLM:
    name = MODEL

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        # from MODELS_DIR or the Hugging Face cache (python download_models.py)
        path = localmodel.find(MODEL)
        if path == MODEL:
            from huggingface_hub import snapshot_download
            path = snapshot_download(MODEL, local_files_only=True)
        self.model = SentenceTransformer(path)

    def similarity(self, texts):
        vecs = self.model.encode(texts, normalize_embeddings=True)
        return [[float(sum(a * b for a, b in zip(u, v))) for v in vecs] for u in vecs]


def embedder(kind, log=print):
    if kind == "off":
        return None
    if kind == "bow":
        return BagOfWords()
    try:
        return MiniLM()
    except ImportError as e:
        if kind == "minilm":
            raise SystemExit("--sdiv minilm needs: pip install sentence-transformers (%s)" % e)
        log("S_div is left out: sentence-transformers cannot be imported: %s "
            "(pip install sentence-transformers, or --sdiv off to silence this)" % e)
        return None
    except OSError:                         # huggingface_hub's "not in the cache" is one
        if kind == "minilm":
            raise SystemExit("--sdiv minilm: %s is neither in MODELS_DIR nor in the Hugging "
                             "Face cache: run python download_models.py" % MODEL)
        log("S_div is left out: %s is not on this machine (python download_models.py)"
            % MODEL)
        return None


def s_div(texts, embed, alpha=10):
    """S_div of a list of action texts, or None when there are fewer than two."""
    texts = [t for t in texts if t and t.strip()]
    n = len(texts)
    if n < 2 or embed is None:
        return None
    sim = embed.similarity(texts)
    d = [sum(1.0 - min(1.0, max(0.0, sim[i][j])) ** alpha for j in range(n) if j != i)
         / (n - 1) for i in range(n)]
    return (sum(d) / n) ** alpha


def one(record, embed, alpha=10):
    """The two S_div numbers of one meeting."""
    spoken = [t for t in record["transcript"] if t["kind"] == "say"]
    by_agent = collections.defaultdict(list)
    for t in spoken:
        by_agent[t["speaker"]].append(t["text"])
    own = [s_div(v, embed, alpha) for v in by_agent.values() if len(v) >= 2]
    own = [x for x in own if x is not None]
    return {"meeting": s_div([t["text"] for t in spoken], embed, alpha),
            "participant": sum(own) / len(own) if own else None,
            "participants_scored": len(own)}


def summarise(records):
    def mean(key):
        xs = [r["sdiv"][key] for r in records if r.get("sdiv") and r["sdiv"][key] is not None]
        return round(sum(xs) / len(xs), 4) if xs else None
    return {"meeting": mean("meeting"), "participant": mean("participant"),
            "meetings_scored": sum(1 for r in records
                                   if r.get("sdiv") and r["sdiv"]["meeting"] is not None)}
