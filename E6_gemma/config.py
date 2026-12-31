"""config.py - every knob of E6_gemma: E6 with Gemma 3 models. Edit this file. Different from E6:
the models, top_k and the memory cap (README.md). Two env vars exist, both set by param/run.sh:
E4_VRAM_GIB (the card's cap) and E4_SMOKE=1 (a rehearsal of everything).

    part                          model                       learns by             reward
    router: notes                 Gemma-3-4B, router LoRA     GRPO over 4 updates   NOTES
                                                              + OPD teacher
    router: next speaker          same LoRA                   GRPO over 4 meetings  R_group
    participants, and the DM's    Gemma-3-12B, shared LoRA    GRPO over 4 meetings  R_group - cost
      turns before it settles
    the settlement                Gemma-3-12B, the DM's LoRA  GRPO over 8 settle-   R_DM
                                                              ments of one record

    R_DM    = S + 0.3 Cd + 0.3 Cm + 0.3 P + 0.5 Q^4 - 0.05 x decoys cited    (class REWARD)
    R_group = mean R_DM over the 8 settlements - 0.01 x turns
    R_i     = R_group - 0.08 x sum of (c_f - 1)/4 over the facts i revealed or said aloud

    Rounds: 1 router | 2a participants, 2b DM on 2a's meetings | 3 router | 4a, 4b as 2a, 2b

    python run.py      baseline on test -> training -> best adapters on test -> report

Importing this file does not import torch (run.py and check.py read it on a laptop).
"""

from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Rehearsal: every stage on 32 train / 16 test scenarios, into runs/E6_gemma_smoke/, with one
# deliberate crash in training to prove that resume works. Never touches the real run.
SMOKE = os.environ.get("E4_SMOKE") == "1"


# ============================================================
# RUN
# ============================================================

class RUN:
    NAME = "E6_gemma_smoke" if SMOKE else "E6_gemma"   # every output goes to runs/<NAME>/
    ROOT = os.path.join(HERE, "runs")
    SEED = 42                       # sampling and the phase partition; the split is fixed
    RESUME = True                   # pick up from the last commit after a crash
    PREFLIGHT_ABORT = True          # stop a fresh run if the preflight fails
    LOG_EPISODES = True             # full transcripts in *.jsonl
    CSV_MAX_CHARS = 4000


def path(*parts):
    """runs/<RUN.NAME>/<parts...>"""
    return os.path.join(RUN.ROOT, RUN.NAME, *parts)


# Output layout. run.py, train.py, evaluate.py and report.py all read these.
CKPT_DIR = path("ckpt")             # latest/ (every step), best/, roundK/
TRAIN_DIR = path("train")           # train.log, train_steps.csv, ...
EVAL_DIR = path("eval")             # <arm>_scenarios.csv, ... per arm
REPORT_DIR = path("report")         # report.log + comparison CSVs


# ============================================================
# DATA  (data_new.zip, byte for byte: the E5.1 files with shorter provenance checks. Same 1,100 scenarios and seed-42 split as E4; checks
#        rewritten, 937 fact texts extended, decoys listed in `decoy_facts`. c_f was scored
#        on the old fact texts and is unchanged)
# ============================================================

class DATA:
    DIR = os.path.join(HERE, "data")
    TRAIN_PATH = os.path.join(DIR, "train.json")    # 720 = 9 seen domains x 80
    VAL_PATH = os.path.join(DIR, "val.json")        # 45: scored after every phase, picks ckpt/best
    TEST_PATH = os.path.join(DIR, "test.json")      # 335 = 135 seen + 200 unseen
    N_TRAIN = 32 if SMOKE else 0    # 0 = all. 32 = 8 scenarios for each of the 4 rounds
    N_VAL = 4 if SMOKE else 0
    N_TEST = 16 if SMOKE else 0


# ============================================================
# DISCLOSURE COST
# ============================================================

class COST:
    """R_i = R_group - LAMBDA * sum over facts disclosed by i of (c_f - 1) / 4.

    A fact costs its owner once: when it is revealed, or when its owner says it aloud in
    speech without revealing it (at least SAID_OVERLAP of the fact's private words; env.
    said_aloud). In E5 21% of the free turns did that, for nothing; for facts the speaker does
    not hold, the same test fires in 1%. The decision-maker citing its own fact in the
    settlement costs nothing: the checks require that citation.

    LAMBDA 0.08: at 0.1 an average reveal only broke even under E5's reward, and E5's
    participants went quiet. The new R_DM spreads a scenario's meetings 1.8x wider (sd 0.194
    against 0.110 on E5's training meetings), so 0.08 weighs like 0.045 did there.
    """
    LAMBDA = 0.08                   # E5: 0.1
    SAID_OVERLAP = 0.5
    PER_AGENT_ADVANTAGE = True      # each participant's own R_i, normalised over the group


def fact_cost(pf: dict) -> float:
    """Normalised disclosure cost of one private fact: (c_f - 1) / 4, in [0, 1]."""
    return (float(pf["c_f"]) - 1.0) / 4.0


# ============================================================
# HARDWARE
# ============================================================

class HW:
    GPU = "cuda:0"                  # the one card both models use. Falls back to cuda:0.
    # One A100 80 GB (79.1 GiB visible): 77 GiB for PyTorch, reserved at stage start (RESERVE),
    # and ~0.6 GiB of CUDA context, so nvidia-smi stays under 78 GiB. Weights ~29 GiB and
    # LoRAs + AdamW ~2 GiB (arithmetic, not measured); the rest is KV cache or the backward.
    # param/gpu_check.py measures the worst case of each before the long run.
    VRAM_GIB = float(os.environ.get("E4_VRAM_GIB") or 77)
    # Take all VRAM_GIB at stage start and keep it until the stage exits (config._reserve),
    # so another job on the card can never squeeze E4 below its training peak.
    RESERVE = True
    # On. Without it the participant model's backward stores every layer's activations, which grow with the
    # sequence: E3 on Vast died there at 50 GiB, and E4's decision-maker sequences are longer
    # (up to ~5k tokens). Same gradients; only the updates get somewhat slower.
    GRAD_CHECKPOINT = True
    # Training runs SCHED.SCENARIOS_PER_STEP x GRPO.GROUP_SIZE episodes in lockstep; this
    # can only cap that number, never raise it.
    # 32 = 8 scenarios x GROUP_SIZE: the algorithm fixes it (more would change the
    # optimiser steps and break comparability with E1-E3), so the spare memory goes to eval.
    ROLLOUT_BATCH = 32
    # Meetings in lockstep at eval. 32 = SETTLE_BATCH, so a block's settlements are one chunk.
    EVAL_BATCH = 32
    # Settlements and note updates are written in chunks of this many sequences. Settlements
    # are the longest (~5.5k + 768 tokens on the 12B). An OOM halves the chunk, not the meeting.
    SETTLE_BATCH = 32
    NOTES_BATCH = 48


def device():
    """HW.GPU if visible, else cuda:0 (under SLURM the allocated card is always cuda:0)."""
    want = HW.GPU
    if not str(want).startswith("cuda:"):
        return want
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:                               # noqa: BLE001 - torch-free callers
        return want
    if n and int(want.split(":")[1]) >= n:
        print("[config] {} not visible ({} GPU(s)) -> cuda:0".format(want, n), flush=True)
        return "cuda:0"
    return want


_CAPPED = set()


def cap_vram(dev, gib=None):
    """Cap PyTorch's allocator at `gib` on `dev`. Going past it raises OOM, which
    env.run_batch answers by halving the batch."""
    gib = HW.VRAM_GIB if gib is None else gib
    d = str(dev)
    if not gib or not d.startswith("cuda") or d in _CAPPED:
        return
    import torch
    if not torch.cuda.is_available():
        return
    idx = torch.device(d).index or 0
    total = torch.cuda.get_device_properties(idx).total_memory
    frac = min(1.0, gib * 1024 ** 3 / total)
    torch.cuda.set_per_process_memory_fraction(frac, idx)
    _CAPPED.add(d)
    print("[config] VRAM cap on {}: {:.1f} of {:.1f} GiB".format(
        d, frac * total / 1024 ** 3, total / 1024 ** 3), flush=True)
    if HW.RESERVE:
        _reserve(torch, d, frac * total)


def _reserve(torch, d, cap_bytes):
    """Hold the whole cap from the start, so a job sharing the card cannot take it.

    Allocate (cap - 1 GiB) once and free it: PyTorch's caching allocator keeps the memory
    (nvidia-smi shows it as ours) and serves every later tensor from it. Only
    torch.cuda.empty_cache() would hand it back, so that becomes a no-op in this process;
    freed blocks are still reused, and expandable_segments keeps fragmentation low.
    The 1 GiB left under the cap is for the small-block pool (tensors < 1 MiB)."""
    want = int(cap_bytes - torch.cuda.memory_reserved(d) - 1024 ** 3)
    if want > 0:
        try:
            with torch.cuda.device(d):
                x = torch.empty(want, dtype=torch.uint8, device=d)
                del x
            # The reserve tensor would otherwise be the recorded peak: reset, so
            # train_steps.csv peak_gib shows what the run really uses.
            torch.cuda.reset_peak_memory_stats(d)
        except Exception as exc:                            # noqa: BLE001
            print("[config] could not reserve {:.1f} GiB on {}: {} - running uncapped-by-"
                  "reservation".format(want / 1024 ** 3, d, str(exc)[:120]), flush=True)
            return
    torch.cuda.empty_cache = lambda *a, **k: None
    print("[config] reserved {:.1f} GiB on {} (held until exit; empty_cache disabled)".format(
        torch.cuda.memory_reserved(d) / 1024 ** 3, d), flush=True)


# ============================================================
# MODELS  (the Gemma pair of ICLR's train_1100_big_gemma: Gemma 3 has no 8B)
# ============================================================

class ROUTER:
    """The chair. One LoRA, two heads: next speaker (GRPO) and notes (GRPO + OPD)."""
    MODEL = "google/gemma-3-4b-it"
    DEVICE = None                   # None = device()
    DTYPE = "bfloat16"
    LORA_R = 32
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.05
    LORA_TARGETS = "auto"           # every nn.Linear
    GRAD_CHECKPOINT = HW.GRAD_CHECKPOINT
    TEMPERATURE = 0.3               # > 0, or every GRPO group is degenerate
    TOP_P = 0.95
    TOP_K = 64                      # Gemma 3's own recommendation (Qwen3: 20)
    MAX_SEQ_LEN = 6144              # E4; was 4096
    NOTES_MAX_TOKENS = 400          # one update (changes only), not the whole table

    LR = 2e-5                       # one AdamW for both heads (they share the LoRA)
    WARMUP = 10                     # router optimiser steps

    # Each head's gradient is scaled to this length before they are added, so each gets a fixed
    # share of the step. In E5 they were simply summed: 2.78 of the 2.89 gradient norm came
    # from next_agent, and the notes hardly trained.
    SHARE_ROUTE = 1.0
    SHARE_NOTES = 1.0               # GRPO on the notes' score
    SHARE_OPD = 0.5                 # distillation from the privileged teacher

    # ---- OPD on the notes ----
    KL_DIRECTION = "forward"        # KL(teacher || student)
    TOKEN_WEIGHTING = True          # TTPO w = H + D - H*D
    POSITIVE_ONLY = True            # distil only updates with advantage > 0
    KL_TEMP = 1.0
    KL_CHUNK = 64
    KL_CLIP = 20.0
    # E4; was 3072. A longer student or teacher input is DROPPED from distillation, and the
    # teacher prompt + notes reaches ~4.0k tokens (token_lengths.py).
    MAX_TRAIN_LEN = 6144


class AGENT:
    """Gemma-3-12B with two LoRAs of the same shape: "agent" (every participant, and the
    decision-maker's turns before it settles) and "dm" (writes the settlement)."""
    MODEL = "google/gemma-3-12b-it"
    DEVICE = None                   # None = device()
    DTYPE = "bfloat16"
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.0              # must stay 0: the scored policy must be the sampled one
    LORA_TARGETS = "auto"
    GRAD_CHECKPOINT = HW.GRAD_CHECKPOINT
    TEMPERATURE = 0.8
    TOP_P = 0.95
    TOP_K = 64                      # Gemma 3's own recommendation (Qwen3: 20)
    # A longer prompt + output is DROPPED from training. E4v2: prompt + settlement reaches ~5.3k
    # tokens (token_lengths.py), ~6.5k if every earlier turn used its full 160 tokens.
    MAX_SEQ_LEN = 7168
    AGENT_MAX_TOKENS = 160          # free / reveal
    SETTLE_MAX_TOKENS = 768         # E4: fuller settlements (E3 used up to ~330 of 400)
    LOGP_CHUNK = 64

    LR = 1e-5
    DM_LR = 1e-5                    # the DM's LoRA gets 90 steps, the participants' 46

    # Which characters of a participant's output GRPO scores.
    #   "text"   the `content` string (free / reveal) or the `settlement` object (settle).
    #            The action keyword is not trained. This is the ICLR choice.
    #   "action" the whole JSON object: keyword, fact_id and text.
    # E2 uses "action" (decided 2026-12-11): with "text" the reveal-or-not choice and the
    # fact_id get no gradient, so the disclosure cost could not change what is disclosed.
    CREDIT_SPAN = "action"


# ============================================================
# GRPO
# ============================================================

class GRPO:
    GROUP_SIZE = 4                  # rollouts per scenario
    ESTIMATOR = "grpo"              # A = (r - mean) / (std + ADV_EPS); "rloo" also works
    ADV_EPS = 1e-4
    ADV_CLIP = 5.0
    LOW_STD_THRESH = 0.05           # diagnostic only: groups whose std is below this
    TTPO_MASK = True                # negative-advantage spans keep only confident errors
    TTPO_KEEP = 0.5


# ============================================================
# SCHEDULE
# ============================================================

class SCHED:
    # Four rounds of 180 disjoint scenarios (720 in all). Rounds 2 and 4 have two phases: the
    # participants train on fresh meetings, then the DM on those same meetings, which it does
    # not replay: it only writes new settlements for them (train_records.jsonl).
    PHASES = ["router", "agent", "dm", "router", "agent", "dm"]
    LABELS = ["1", "2a", "2b", "3", "4a", "4b"]
    # -> 23 optimiser steps per router or agent phase, 45 per dm phase. A dm step has 4
    # scenarios x 4 meetings x 8 settlements = 128 settlements in 16 groups of 8.
    SCENARIOS_PER_STEP = {"router": 8, "agent": 8, "dm": 4}
    MEETINGS = GRPO.GROUP_SIZE      # per scenario, in every phase
    GRAD_CLIP = 1.0
    CHUNK_RETRIES = 1               # extra attempts for a failed rollout chunk
    MAX_CONSEC_FAILS = 6            # consecutive skipped chunks -> exit, run.py restarts


# ============================================================
# ENVIRONMENT  (decided; see IJCAI/training_architecture.md)
# ============================================================

class ENV:
    TURN_CAP_FIXED = 12             # every meeting has this many turns
    # The decision-maker always takes turn 1 and cannot settle on it. Forced, so it is not a
    # router choice and not a router training sample. prompts.py reads this name too.
    DM_OPENS = True
    MAX_TURNS_PER_AGENT = 3
    DM_EXEMPT_FROM_CAP = True       # the decision-maker can always be routed to
    SEED_NOTES = True               # the router notes the plan before turn 1
    # The last turn goes to the decision-maker, which must settle. Not a router choice either.
    LAST_TURN_HANDOVER = True


# ============================================================
# PROMPTS  (prompts.py; E1 wording, see its docstring)
# ============================================================

class PROMPT:
    MAX_HISTORY_LINES = None        # E5.1: the whole dialogue (at most 11 earlier turns)
    # What a participant sees about itself. The router never sees any of these.
    SHOW_PERSONALITY = True         # the agent's `personality` paragraph
    SHOW_TRAITS = True              # its `big_five` scores, with a one-line reading each
    SHOW_MOTIVES = True             # each own fact's `motive`, shown as "your stake"
    SHOW_TRIGGERS = False           # each own fact's `trigger`; off = an ablation to try


# ============================================================
# REWARD
# ============================================================

class REWARD:
    """One settlement (0 if it is unreadable):

        R_DM = SUCCESS * S + DECISION * Cd + COMMITMENT * Cm + PROVENANCE * P
               + COMPLETE * Q ** COMPLETE_POW - DECOY * decoys cited

        S   1 if every check passes         Cd  share of the decision-field checks passed
        P   share of provenance checks      Cm  share of the commitment checks passed
        Q   share of all checks passed: each further check is worth more near the end

    R_group = mean R_DM over the settlements of the final record + TURN * turns

    Guards, for training only (reports use the official grading): DECOY, and only the first
    MAX_COMMITMENTS commitments are graded (no scenario needs more than 5).

    DECOY 0.05 (decided 2026-12-26), with S and Q^4 kept: losing both at the first decoy cut a
    perfect settlement from 2.40 to 0.875, and 2 of E5's 6 successes cite one. Known risk: on
    E5's saved test meetings, citing and pasting every fact earns 0.831, the same as an honest
    settlement, and beats what E5 wrote in 60% of the meetings (at 0.10: 0.692, 33%). Watch
    any_trap_cited in validation.csv (E5's test: 0.25); if it climbs, raise DECOY.
    """
    SUCCESS = 1.0
    DECISION = 0.3
    COMMITMENT = 0.3
    PROVENANCE = 0.3
    COMPLETE = 0.5
    COMPLETE_POW = 4
    TURN = -0.01
    DECOY = 0.05
    MAX_COMMITMENTS = 6


class SETTLE:
    """Settlements written per final record. The first one is the meeting's official result."""
    N_TRAIN = 8
    N_VAL = 4
    N_EVAL = 1                      # test: one, as in every earlier run
    # Sampling temperature of the 8 settlements the DM is trained on (rounds 2b, 4b). Everywhere
    # else, test included, AGENT.TEMPERATURE. At 0.8 all 8 scored the same in 13 of 32 meetings.
    # 1.2 is E6's value, picked on Qwen; the rehearsal checks it.
    TRAIN_TEMP = 1.2


class NOTES:
    """Score of the notes after an update: the mean over the content checks (and over facts
    noted as an action although no commitment comes from them, -1 each).

        settled and right      +1
        settled but wrong      -1
        left open              LEFT_OPEN if the deciding facts are on the record, else 0

    LEFT_OPEN is below 0 because in E5 a value the notes did write was right only ~49% of the
    time: with 0 for "open", never writing anything would score as well as trying. An update
    in a broken format scores -1.
    """
    LEFT_OPEN = -0.5
    BRANCH = 4                      # updates sampled from the same state (router phases)
    BRANCH_P = 0.5                  # at this share of the updates; the others take one sample
    # Temperature of samples 2-4. The first is the one the meeting uses, at ROUTER.TEMPERATURE.
    # With all four at 0.3, 97 of 99 groups tied in the first rehearsal: nothing to learn from.
    # 1.6 is E6's value, picked on Qwen; the rehearsal checks that it works on Gemma too.
    BRANCH_TEMP = 1.6


# ============================================================
# ANSWER MATCHING  (softmatch.py)
# ============================================================

class MATCH:
    """How a quoted literal in a content check is compared with a settlement string.

    SOFT False -> the dataset's exact string semantics, nothing else.
    SOFT True  -> a check passes on the first of (softmatch.py docstring has the details):
                  1. exact: containment ignoring case (`in`), equal after normalising (`==`)
                  2. words: the literal's words in any order, stemmed ('4pm today' ==
                     'today at 4 pm', 'two-week extension' in 'extension of two weeks')
                  3. model score >= THRESHOLD, only if every number matches AND
                     >= BERT_MIN_MISSING literal words are missing. E2 model: EmbeddingGemma
                     cosine (for `in`, the best of the whole value and its clauses).
    The strict grade is always computed as well and reported next to the soft one.

    Why EmbeddingGemma, not BERTScore (E1): on 13 hand-made pairs (PARAM, 2026-12-11,
    MATCH_MODELS/results.md) EmbeddingGemma was the only model with one threshold that
    separates them: every true match >= 0.880 (Halvorsen Drivetrain / Drive-train Ltd),
    every non-match <= 0.816 ($9,000 / $8,000); Monday/Friday 0.70, Room B/C 0.78,
    increase/decrease 0.70. BERTScore (roberta-large, rescaled) scored '4pm today' vs
    'today 4pm' 0.69 but Room B/C 0.92 and $9,000/$8,000 0.97; BERT-2018 was worse.
    The guards stay: 13 pairs is a small sample, and a one-word swap is still the answer.
    "BERT" in the names below (BERT, BERT_MIN_MISSING, bert_hits, *_nobert) means the
    model step, whichever SCORER it uses.
    """
    # E4v2: off. The E5.1 checks already accept synonyms, word forms, date and number formats,
    # and test single characters of a value (v[1] == ","), which the soft rewrite would blur.
    # On E4's 670 saved settlements soft and exact agree on every check.
    SOFT = False
    WORD_MATCH = True               # test 2
    BERT = True                     # test 3 (False: tests 1-2 only, no model needed)
    BERT_MIN_MISSING = 2            # the model decides only if >= 2 literal words are absent
    SCORER = "bertscore"            # E4: as E3 actually ran on PARAM (it decided 0 checks there)
    if SCORER == "embeddinggemma":
        MODEL = "google/embeddinggemma-300m"
        PROMPT = "STS"              # its prompt 'task: sentence similarity | query: '
        THRESHOLD = 0.85            # cosine; the 13 pairs split between 0.816 and 0.880
        MAX_LEN = 256
    else:
        MODEL = "roberta-large"     # bert_score default for English
        LANG = "en"
        RESCALE = True              # baseline-rescaled scores, so 0.75 means something
        THRESHOLD = 0.75
    # Every number in the literal must appear in the value. BERTScore alone scores
    # '$9,000' against '$8,000' at 0.97 (EmbeddingGemma 0.82).
    NUMBERS_MUST_MATCH = True
    # 'lit' not in s / s != 'lit' stay exact. These checks exclude a wrong value; a soft
    # match would fail correct settlements that merely resemble the excluded value.
    SOFT_NEGATIONS = False
    BATCH = 256
    DEVICE = None                   # None = the router's device
    CACHE_MAX = 500_000             # (literal, value) pairs kept in memory


# ============================================================
# EVALUATION
# ============================================================

class EVAL:
    # (tag, adapters on?). baseline runs before training, trained after it.
    BASELINE = "baseline"           # Gemma-3-4B router + Gemma-3-12B agents, no LoRA
    TRAINED = "trained"             # ckpt/best (highest validation score)
    LAST = "last"                   # ckpt/latest; not run by run.py: python evaluate.py last
    N_BOOT = 2000                   # bootstrap resamples in report.py
    VERBOSE = True
    # Warn (not stop) if fewer of the baseline's test settlements than this are readable.
    SETTLE_WARN = 0.5
