"""The PPDPP planner: a RoBERTa encoder with a linear head over the dialogue acts.

Two stages, as in the paper:
  * sft()     supervised warm start on act-labelled chair turns (cross-entropy)
  * update()  REINFORCE on one finished meeting: loss = -sum_t log pi(a_t | s_t) * G_t

What is upstream PPDPP, unchanged:
  the encoder and its pooled output, dropout 0.5, the linear head, the input (dialogue
  history, newest turns kept, 512 tokens), AdamW at 6e-6 with linear warm-up for the warm
  start and 1e-6 for RL, gamma 0.999, one update per meeting, a sampled act in training.

What is different, and why:
  * RETURN NORMALISATION (--return_norm). Upstream standardises the returns inside each
    meeting: (G - mean) / std over that meeting's own steps. A meeting here gives the
    planner one or two decisions. With two, that formula always yields exactly -0.707 and
    +0.707, in an order fixed by which step came first and not by anything the planner
    did - every update would push the same way whatever happened. The default here,
    "running", standardises against the last 500 returns across meetings instead, which
    is an ordinary REINFORCE baseline. "episode" reproduces upstream exactly.
  * GREEDY ACTS AT TEST TIME are taken with dropout off. Upstream leaves dropout on, which
    makes "greedy" evaluation random.
  * A turn longer than the whole input window is cut to fit. Upstream drops it and feeds
    the encoder an empty input.

`--planner tiny` (a small random RoBERTa, no download) and `--planner stub` (a lookup
table, no torch) exist so the scripts can be smoke-tested; they are not baselines.
"""
import collections
import json
import math
import os
import random
import zlib

from common import localmodel


# ---------------------------------------------------------------- shared pieces
class ReturnNormaliser:
    def __init__(self, mode="running", window=500, warmup=20):
        assert mode in ("running", "episode", "none"), mode
        self.mode, self.warmup = mode, warmup
        self.recent = collections.deque(maxlen=window)

    def __call__(self, returns):
        returns = [float(r) for r in returns]
        if self.mode == "none":
            return returns
        if self.mode == "episode":
            if len(returns) < 2:
                return returns                  # upstream: a single step is left as it is
            mean = sum(returns) / len(returns)
            std = math.sqrt(sum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
            return [(r - mean) / (std + 1.19e-7) for r in returns]
        seen = list(self.recent)
        self.recent.extend(returns)
        if len(seen) < self.warmup:
            return returns                      # too few to estimate a scale: raw returns
        mean = sum(seen) / len(seen)
        std = math.sqrt(sum((r - mean) ** 2 for r in seen) / (len(seen) - 1))
        return [(r - mean) / (std + 1e-6) for r in returns]

    def state(self):
        return list(self.recent)

    def load(self, values):
        self.recent.clear()
        self.recent.extend(values)


def discounted_returns(rewards, gamma):
    out, running = [], 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        out.insert(0, running)
    return out


def chair_turns_in(state):
    """How many turns of the meeting so far are the chair's. Only the stub uses this."""
    names = [t["role"] for t in state[1:]]
    return names.count(names[0]) if names else 0


# ---------------------------------------------------------------- the real planner
def make_planner(args, acts):
    if args.planner == "stub":
        return StubPlanner(acts)
    return TorchPlanner(args.planner, acts, args.max_seq_length, args.dropout)


class _HashTokenizer:
    """Whitespace words hashed into a small vocabulary. For --planner tiny only."""
    cls_token_id, pad_token_id, sep_token_id = 0, 1, 2

    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, text, add_special_tokens=False):
        return [4 + zlib.crc32(w.encode("utf-8")) % (self.vocab - 4) for w in text.split()]


class TorchPlanner:
    kind = "torch"

    def __init__(self, name, acts, max_seq_length=512, dropout=0.5):
        import torch
        from torch import nn
        self.torch, self.nn = torch, nn
        self.name, self.acts, self.max_len = name, list(acts), max_seq_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if name == "tiny":
            from transformers import RobertaConfig, RobertaModel
            vocab = 4096
            self.tok = _HashTokenizer(vocab)
            self.encoder = RobertaModel(RobertaConfig(
                vocab_size=vocab, hidden_size=64, num_hidden_layers=2,
                num_attention_heads=2, intermediate_size=128,
                max_position_embeddings=max_seq_length + 2, pad_token_id=1))
        else:
            from transformers import AutoModel, AutoTokenizer
            self.tok = localmodel.load(AutoTokenizer, name)
            self.encoder = localmodel.load(AutoModel, name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, len(self.acts))
        self.module = nn.ModuleDict({"encoder": self.encoder, "dropout": self.dropout,
                                     "head": self.head}).to(self.device)
        self.saved_log_probs = []
        self.rl_optimizer = None

    # ---- input ----
    def encode(self, state):
        """[CLS] turn </s> turn </s> ... keeping the newest turns that fit."""
        budget, pieces = self.max_len - 1, []
        for turn in reversed(state):
            ids = self.tok.encode("%s: %s" % (turn["role"], turn["content"]),
                                  add_special_tokens=False) + [self.tok.sep_token_id]
            if len(ids) > budget:
                if not pieces:
                    pieces.insert(0, ids[-budget:])
                break
            pieces.insert(0, ids)
            budget -= len(ids)
        return [self.tok.cls_token_id] + [i for p in pieces for i in p]

    def _batch(self, states):
        torch = self.torch
        rows = [self.encode(s) for s in states]
        width = max(len(r) for r in rows)
        pad = self.tok.pad_token_id
        ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.device)
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows],
                            device=self.device)
        return ids, mask

    def _logits(self, states):
        ids, mask = self._batch(states)
        pooled = self.encoder(input_ids=ids, attention_mask=mask).pooler_output
        return self.head(self.dropout(pooled))

    # ---- acting ----
    def select(self, state, greedy=False):
        """-> (act, probabilities). A sampled act's log-probability is kept for update()."""
        torch = self.torch
        if greedy:
            self.module.eval()
            with torch.no_grad():
                probs = torch.softmax(self._logits([state]), dim=-1)[0]
            return self.acts[int(probs.argmax())], [float(p) for p in probs]
        self.module.train()
        probs = torch.softmax(self._logits([state]), dim=-1)[0]
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        self.saved_log_probs.append(dist.log_prob(action))
        return self.acts[int(action)], [float(p) for p in probs.detach()]

    # ---- REINFORCE ----
    def start_rl(self, lr):
        # eps and weight decay as in the AdamW upstream used (transformers' own)
        self.rl_optimizer = self.torch.optim.AdamW(self.module.parameters(), lr=lr,
                                                   eps=1e-6, weight_decay=0.0)

    def update(self, normalised_returns):
        """One gradient step from one meeting. -> the loss, or None if no act was sampled."""
        torch = self.torch
        if not self.saved_log_probs:
            return None
        weights = torch.tensor(normalised_returns, device=self.device, dtype=torch.float)
        loss = -(torch.stack(self.saved_log_probs) * weights).sum()
        self.rl_optimizer.zero_grad()
        loss.backward()
        self.rl_optimizer.step()
        self.saved_log_probs = []
        return float(loss.detach())

    def discard_episode(self):
        self.saved_log_probs = []

    # ---- supervised warm start ----
    def predict(self, states, batch_size=16):
        torch = self.torch
        self.module.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(states), batch_size):
                probs = torch.softmax(self._logits(states[i:i + batch_size]), dim=-1)
                out += [[float(p) for p in row] for row in probs]
        return out

    def _nll(self, rows, batch_size=16):
        probs = self.predict([r["state"] for r in rows], batch_size)
        return -sum(math.log(max(p[self.acts.index(r["act"])], 1e-12))
                    for p, r in zip(probs, rows)) / max(1, len(rows)), probs

    def sft(self, train_rows, valid_rows, hp, on_epoch):
        """hp: epochs, lr, batch_size, warmup_steps, weight_decay, max_grad_norm, seed.
        on_epoch(epoch, train_loss, valid_loss, valid_probs) -> True if this is the best
        epoch so far (the caller then saves the planner). -> list of per-step losses."""
        torch, nn = self.torch, self.nn
        decay, no_decay = [], []
        for n, p in self.module.named_parameters():
            (no_decay if ("bias" in n or "LayerNorm" in n) else decay).append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": hp["weight_decay"]},
             {"params": no_decay, "weight_decay": 0.0}], lr=hp["lr"], eps=1e-8)
        steps_per_epoch = math.ceil(len(train_rows) / hp["batch_size"])
        total = steps_per_epoch * hp["epochs"]
        warmup = min(hp["warmup_steps"], max(1, total // 10)) \
            if hp["warmup_steps"] >= total else hp["warmup_steps"]

        def schedule(step):
            if step < warmup:
                return step / max(1, warmup)
            return max(0.0, (total - step) / max(1, total - warmup))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        loss_fn = nn.CrossEntropyLoss()
        rng = random.Random(hp["seed"])
        step_losses = []
        for epoch in range(1, hp["epochs"] + 1):
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            self.module.train()
            running = []
            for i in range(0, len(order), hp["batch_size"]):
                batch = [train_rows[j] for j in order[i:i + hp["batch_size"]]]
                labels = torch.tensor([self.acts.index(r["act"]) for r in batch],
                                      device=self.device)
                loss = loss_fn(self._logits([r["state"] for r in batch]), labels)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.module.parameters(), hp["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                running.append(float(loss.detach()))
                step_losses.append(running[-1])
            valid_loss, valid_probs = self._nll(valid_rows) if valid_rows else (None, [])
            on_epoch(epoch, sum(running) / max(1, len(running)), valid_loss, valid_probs)
        return step_losses

    # ---- disk ----
    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.torch.save(self.module.state_dict(), os.path.join(folder, "planner.pt"))
        with open(os.path.join(folder, "planner.json"), "w", encoding="utf-8") as f:
            json.dump({"kind": self.kind, "name": self.name, "acts": self.acts,
                       "max_seq_length": self.max_len}, f, indent=1)

    def load(self, folder):
        _check_meta(folder, self)
        state = self.torch.load(os.path.join(folder, "planner.pt"), map_location=self.device)
        self.module.load_state_dict(state)


def _check_meta(folder, planner):
    path = os.path.join(folder, "planner.json")
    if not os.path.exists(path):
        raise SystemExit("%s holds no saved planner" % folder)
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta["kind"] != planner.kind or meta["acts"] != planner.acts:
        raise SystemExit("the planner saved in %s (%s, acts %s) is not the kind this run "
                         "asked for (%s, acts %s) - pass the same --planner"
                         % (folder, meta["kind"], meta["acts"], planner.kind, planner.acts))
    return meta


# ---------------------------------------------------------------- smoke-test stand-in
class StubPlanner:
    """One row of act preferences per number of chair turns so far. No torch. Learns by
    the same REINFORCE rule, so the scripts around it behave as they do with the real
    planner. FOR SMOKE TESTS ONLY."""
    kind = "stub"

    def __init__(self, acts):
        self.name, self.acts = "stub", list(acts)
        self.logits = [[0.0] * len(self.acts) for _ in range(4)]
        self.saved = []
        self.lr = 0.0
        self.rng = random.Random(0)

    def _row(self, state):
        return min(chair_turns_in(state), len(self.logits) - 1)

    def _probs(self, row):
        top = max(self.logits[row])
        exp = [math.exp(v - top) for v in self.logits[row]]
        return [e / sum(exp) for e in exp]

    def select(self, state, greedy=False):
        row = self._row(state)
        probs = self._probs(row)
        if greedy:
            return self.acts[probs.index(max(probs))], probs
        action = self.rng.choices(range(len(self.acts)), weights=probs)[0]
        self.saved.append((row, action, probs))
        return self.acts[action], probs

    def start_rl(self, lr):
        self.lr = lr

    def update(self, normalised_returns):
        if not self.saved:
            return None
        loss = 0.0
        for (row, action, probs), g in zip(self.saved, normalised_returns):
            loss += -math.log(max(probs[action], 1e-12)) * g
            for k in range(len(self.acts)):
                grad = (1.0 if k == action else 0.0) - probs[k]
                self.logits[row][k] += self.lr * g * grad
        self.saved = []
        return loss

    def discard_episode(self):
        self.saved = []

    def predict(self, states, batch_size=16):
        return [self._probs(self._row(s)) for s in states]

    def sft(self, train_rows, valid_rows, hp, on_epoch):
        step_losses = []
        for epoch in range(1, hp["epochs"] + 1):
            losses = []
            for r in train_rows:
                row, k = self._row(r["state"]), self.acts.index(r["act"])
                probs = self._probs(row)
                losses.append(-math.log(max(probs[k], 1e-12)))
                for j in range(len(self.acts)):
                    self.logits[row][j] += 0.05 * ((1.0 if j == k else 0.0) - probs[j])
            step_losses += losses
            probs = self.predict([r["state"] for r in valid_rows])
            valid_loss = -sum(math.log(max(p[self.acts.index(r["act"])], 1e-12))
                              for p, r in zip(probs, valid_rows)) / max(1, len(valid_rows))
            on_epoch(epoch, sum(losses) / max(1, len(losses)), valid_loss, probs)
        return step_losses

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "planner.json"), "w", encoding="utf-8") as f:
            json.dump({"kind": self.kind, "name": self.name, "acts": self.acts,
                       "logits": self.logits}, f, indent=1)

    def load(self, folder):
        self.logits = _check_meta(folder, self)["logits"]
