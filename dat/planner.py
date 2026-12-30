"""The planner: the only thing DAT trains.

    s            the state, normalised per dimension (mean and deviation over the states of
                 the stage-1 corpus)
    clone(s)     stage 1's action in R^64. The authors' Actor_BC sizes: d -> d -> 64 -> 64,
                 SiLU between the layers
    delta(s)     the RL head of stage 2 (paper Appendix B, Eq. 8: a residual on top of the
                 FROZEN clone). The authors' Actor sizes: d -> d -> d -> 64, SiLU, last layer
                 zero at the start, so RL starts exactly at the clone
    action       clone(s) + delta(s)
    prefix       action -> L = 2 embeddings, through the up-mapping W

THE UP-MAPPING W (decision D7)
    pca          (chosen; paper Appendix A, the released code's default) the first 64
                 principal components of the model's token-embedding matrix: fixed, never
                 trained. action @ W is ONE vector of the width of a word embedding,
                 repeated L times. The components have length 1, so the prefix is exactly as
                 long as the action.
    selfclone    (the paper's main text) a linear map 64 -> L x d, trained in stage 1 with the
                 clone and frozen afterwards.

WHAT THE SOURCES LEAVE OPEN, AND WHAT IS DONE HERE
  * With the PCA up-mapping the paper says stage 1 is no longer NEEDED, and the released
    code starts RL from a random planner and a buffer of random directions. Here stage 1
    still fits the planner (through the fixed W), because decisions D6 (noise around the
    clone), D8 (a residual on the clone) and D11 (a self-clone row) are built on it.
  * Eq. 8 writes the clone on the raw state. Normalising its input is the same family of
    functions (the first layer can undo it) and is better conditioned.
  * delta is kept inside (-max_delta, max_delta) per dimension by a tanh that is the
    identity near 0: TD3's bounded action, on the residual. The buffer only holds actions
    within a few noise deviations of the clone; outside them the critic is guessing.
  * The released code rescales every action to length 1; the paper does not say so, and
    adding N(0, 0.25) noise to an action of fixed length would not be the paper's buffer.
    Not done.
"""
import json
import os

META, BASE, HEAD = "planner.json", "base.pt", "head.pt"


def principal_components(matrix, k):
    """The first k principal components of the rows of `matrix` (centred, unit length;
    what sklearn's PCA(...).components_ gives, up to sign). -> (components k x d, share of
    the variance they carry)."""
    import torch
    x = matrix.detach().float()
    mean = x.mean(0)
    cov = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=x.device)
    for i in range(0, x.shape[0], 16384):
        c = (x[i:i + 16384] - mean).double()
        cov += c.T @ c
    values, vectors = torch.linalg.eigh(cov / max(1, x.shape[0] - 1))
    order = torch.argsort(values, descending=True)[:k]
    comps = vectors[:, order].T
    big = comps.abs().argmax(1)                      # fix the sign: largest entry positive
    comps = comps * torch.sign(comps[torch.arange(k, device=comps.device), big]).unsqueeze(1)
    return comps.float().cpu(), float(values[order].sum() / values.sum())


def _nets(torch, d, h, a):
    nn = torch.nn
    clone = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, a), nn.SiLU(),
                          nn.Linear(a, a))
    head = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                         nn.Linear(h, a))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return clone, head


class Planner:
    def __init__(self, meta, components=None, device="cpu"):
        """meta: d_state, d_model, action_dim, n_prefix, hidden, upmap, max_delta, steer,
        steer_settlement, llm."""
        import torch
        self.torch, self.meta = torch, dict(meta)
        m = self.meta
        self.device = torch.device(device)
        self.clone, self.head = _nets(torch, m["d_state"], m["hidden"], m["action_dim"])
        self.mean = torch.zeros(m["d_state"])
        self.std = torch.ones(m["d_state"])
        self.components, self.up = None, None
        if m["upmap"] == "pca":
            self.components = components if components is not None else \
                torch.zeros(m["action_dim"], m["d_model"])
        else:
            self.up = torch.nn.Linear(m["action_dim"], m["n_prefix"] * m["d_model"])
        self.to(self.device)

    def to(self, device):
        self.device = self.torch.device(device)
        for name in ("clone", "head", "up"):
            net = getattr(self, name)
            if net is not None:
                net.to(self.device)
        self.mean, self.std = self.mean.to(self.device), self.std.to(self.device)
        if self.components is not None:
            self.components = self.components.to(self.device)
        return self

    def set_stats(self, states):
        self.mean = states.float().mean(0).to(self.device)
        self.std = states.float().std(0, unbiased=False).to(self.device)

    # ---- the pieces (with gradients) ----
    def norm(self, s):
        return (s.to(self.device).float() - self.mean) / (self.std + 1e-6)

    def clone_action(self, s):
        return self.clone(self.norm(s))

    def delta(self, s, head=None):
        b = self.meta["max_delta"]
        return b * self.torch.tanh((head or self.head)(self.norm(s)) / b)

    def prefix(self, action):
        """R^64 -> L x d."""
        a = action.to(self.device)
        if self.components is not None:
            return (a @ self.components).unsqueeze(0).repeat(self.meta["n_prefix"], 1)
        return self.up(a).reshape(self.meta["n_prefix"], self.meta["d_model"])

    # ---- playing ----
    def act(self, state, which):
        """-> (the clone's action, the action of `which`), no gradient."""
        with self.torch.no_grad():
            clone = self.clone_action(state)
            return clone.cpu(), (clone if which == "clone"
                                 else clone + self.delta(state)).cpu()

    def stage1_parameters(self):
        return list(self.clone.parameters()) + \
            (list(self.up.parameters()) if self.up is not None else [])

    def reset_head(self, seed):
        """A new RL head with a zero last layer: RL starts at the clone."""
        torch = self.torch
        state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        m = self.meta
        self.head = _nets(torch, m["d_state"], m["hidden"], m["action_dim"])[1]
        self.head.to(self.device)
        torch.random.set_rng_state(state)

    def n_parameters(self):
        def n(net):
            return sum(p.numel() for p in net.parameters()) if net is not None else 0
        return {"clone": n(self.clone), "up_mapping_trained": n(self.up), "rl_head": n(self.head)}

    # ---- files ----
    def base_state(self):
        def cpu(sd):
            return {k: v.detach().cpu().clone() for k, v in sd.items()}
        return {"clone": cpu(self.clone.state_dict()),
                "up": cpu(self.up.state_dict()) if self.up is not None else None,
                "components": None if self.components is None else self.components.cpu(),
                "mean": self.mean.cpu(), "std": self.std.cpu()}

    def load_base(self, st):
        self.clone.load_state_dict(st["clone"])
        if self.up is not None:
            self.up.load_state_dict(st["up"])
        if st["components"] is not None:
            self.components = st["components"].to(self.device)
        self.mean, self.std = st["mean"].to(self.device), st["std"].to(self.device)

    def save(self, folder, extra=None):
        """The whole planner: planner.json, base.pt (stage 1), head.pt (the RL head)."""
        os.makedirs(folder, exist_ok=True)
        self.torch.save(self.base_state(), os.path.join(folder, BASE))
        self.save_head(folder)
        with open(os.path.join(folder, META), "w", encoding="utf-8") as f:
            json.dump(dict(self.meta, **(extra or {})), f, indent=1)

    def save_head(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.torch.save({k: v.detach().cpu() for k, v in self.head.state_dict().items()},
                        os.path.join(folder, HEAD))

    def load_head(self, folder):
        self.head.load_state_dict(self.torch.load(os.path.join(folder, HEAD),
                                                  map_location="cpu"))
        self.head.to(self.device)


def load(folder, device="cpu", head=None):
    """A planner from save()'s folder; `head`: a checkpoint folder whose RL head to use."""
    import torch
    path = os.path.join(folder, META)
    if not os.path.exists(path):
        raise SystemExit("%s holds no planner (no %s)" % (folder, META))
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    p = Planner(meta, device=device)
    p.load_base(torch.load(os.path.join(folder, BASE), map_location="cpu"))
    p.load_head(head or folder)
    return p


def check_fits(planner, steerer):
    """Stops on a model of another width; -> a warning when only the name differs."""
    m = planner.meta
    if m["d_model"] != steerer.d_model or m["d_state"] != steerer.d_state:
        raise SystemExit("this planner was fitted on %s (width %d); the model is %s (width "
                         "%d)" % (m["llm"], m["d_model"], steerer.name, steerer.d_model))
    if m["llm"] != steerer.name:
        return "the planner was fitted on %s and is used on %s" % (m["llm"], steerer.name)
    return None
