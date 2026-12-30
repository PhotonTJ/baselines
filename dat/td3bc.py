"""TD3+BC on a fixed buffer. No language model is loaded or called here.

THE BUFFER (step 2 writes it as buffer.npz), one row per step of a meeting:
    state    the planner's input, not normalised
    clone    the self-cloned action for that state
    action   what was played: clone + noise
    reward, next (row of the same participant's next step, -1 = the meeting ended),
    episode, t, uid

THE ALGORITHM (Fujimoto & Gu 2021; constants from the released code and CORL)
    two critics Q(s, a), each the released code's: d + 64 -> d -> 256 -> 1, SiLU, output
    (x + 1) / 2. Inputs normalised per dimension over the buffer.
    target    y = r + gamma * min(Q1', Q2')(s', a')   with
              a' = clone(s') + clip(delta'(s') + clipped noise, +-max_delta);  y = r at the end
    critic    mean squared error, every step
    actor     every --policy_freq steps:  - lambda * mean Q1(s, pi(s)) + mean (pi(s) - a)^2
              with lambda = alpha / mean |Q1|;  alpha = 0: - mean Q1 only (the released
              code's default)
    targets   Polyak averaging with tau, when the actor is updated

THE MSE IS PLAIN: the paper mentions "a weighted MSE" without saying what is weighted; the
released code has none.

IS THE CRITIC WORTH FOLLOWING? `evaluate` gives the correlation between Q(s, a) and what the
meeting went on to earn, over all steps and within a scenario (the same scenario was played
several times with different noise: only the within-scenario part can tell a good action from
an easy scenario, and it is the only part the planner can use). On rows the critic was
trained on that number flatters it, so step 2 first runs a throw-away training with a share
of the scenarios left out (--critic_check) and evaluates there; the real run then uses the
whole buffer.
"""
import copy
import math


def _critic(torch, d, a):
    nn = torch.nn
    return nn.Sequential(nn.Linear(d + a, d), nn.SiLU(), nn.Linear(d, 256), nn.SiLU(),
                         nn.Linear(256, 1))


def returns(reward, nxt, gamma):
    """Discounted return from each step (rows of an episode are in order)."""
    g = [0.0] * len(reward)
    for i in range(len(reward) - 1, -1, -1):
        g[i] = float(reward[i]) + (gamma * g[int(nxt[i])] if nxt[i] >= 0 else 0.0)
    return g


def correlation(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def centred(values, groups):
    """values minus the mean of their group."""
    tot = {}
    for v, g in zip(values, groups):
        a = tot.setdefault(g, [0.0, 0])
        a[0] += v
        a[1] += 1
    return [v - tot[g][0] / tot[g][1] for v, g in zip(values, groups)]


class TD3BC:
    def __init__(self, planner, buf, args):
        """buf: the arrays of buffer.npz (rows to train on). planner: its RL head is trained
        in place; nothing else of it changes."""
        import torch
        self.torch, self.planner, self.args = torch, planner, args
        self.dev = planner.device
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=self.dev)  # noqa
        self.s, self.a, self.c = t(buf["state"]), t(buf["action"]), t(buf["clone"])
        self.r = t(buf["reward"])
        self.next = t(buf["next"], torch.long)
        self.s_mean, self.s_std = self.s.mean(0), self.s.std(0, unbiased=False) + 1e-6
        self.a_mean, self.a_std = self.a.mean(0), self.a.std(0, unbiased=False) + 1e-6
        d, k = self.s.shape[1], self.a.shape[1]
        self.q1, self.q2 = (_critic(torch, d, k).to(self.dev) for _ in range(2))
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.head_t = copy.deepcopy(planner.head)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()),
                                      lr=args.critic_lr)
        self.opt_pi = torch.optim.Adam(planner.head.parameters(), lr=args.actor_lr)
        self.gen = torch.Generator().manual_seed(args.seed)
        self.steps = 0

    def q(self, net, s, a):
        x = self.torch.cat([(s - self.s_mean) / self.s_std, (a - self.a_mean) / self.a_std], -1)
        return ((net(x) + 1) / 2).squeeze(-1)

    def step(self):
        torch, args, b = self.torch, self.args, self.planner.meta["max_delta"]
        F = torch.nn.functional
        self.steps += 1
        n = self.s.shape[0]
        idx = torch.randint(0, n, (args.batch_size,), generator=self.gen).to(self.dev)
        s, a, c, r, nxt = self.s[idx], self.a[idx], self.c[idx], self.r[idx], self.next[idx]
        with torch.no_grad():
            alive = (nxt >= 0).float()
            j = nxt.clamp(min=0)
            s2, c2 = self.s[j], self.c[j]
            noise = (torch.randn(a.shape, generator=self.gen).to(self.dev)
                     * args.policy_noise * b).clamp(-args.noise_clip * b, args.noise_clip * b)
            a2 = c2 + (self.planner.delta(s2, self.head_t) + noise).clamp(-b, b)
            y = r + args.gamma * alive * torch.minimum(self.q(self.q1_t, s2, a2),
                                                       self.q(self.q2_t, s2, a2))
        q1, q2 = self.q(self.q1, s, a), self.q(self.q2, s, a)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_q.zero_grad(set_to_none=True)
        loss_q.backward()
        self.opt_q.step()
        out = {"step": self.steps, "critic_loss": float(loss_q.detach()) / 2,
               "q_mean": float(q1.detach().mean()), "target_mean": float(y.mean())}
        if self.steps % args.policy_freq == 0:
            pi = c + self.planner.delta(s)
            q = self.q(self.q1, s, pi)
            bc = F.mse_loss(pi, a)
            lam = args.alpha / float(q.detach().abs().mean().clamp(min=1e-8)) \
                if args.alpha > 0 else 1.0
            loss = -lam * q.mean() + (bc if args.alpha > 0 else 0.0)
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_pi.step()
            out.update(actor_loss=float(loss.detach()), bc_loss=float(bc.detach()),
                       q_of_policy=float(q.detach().mean()), lam=lam)
            with torch.no_grad():
                for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t),
                                 (self.planner.head, self.head_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - args.tau).add_(args.tau * p)
        return out

    def evaluate(self, buf, ret):
        """The critic and the policy on rows `buf` (the held-out scenarios, or the training
        rows). ret: what each step went on to earn."""
        torch = self.torch
        if not len(buf["reward"]):
            return None
        s = torch.as_tensor(buf["state"], dtype=torch.float32, device=self.dev)
        a = torch.as_tensor(buf["action"], dtype=torch.float32, device=self.dev)
        c = torch.as_tensor(buf["clone"], dtype=torch.float32, device=self.dev)
        with torch.no_grad():
            q = self.q(self.q1, s, a).cpu().tolist()
            d = self.planner.delta(s)
            gain = (self.q(self.q1, s, c + d) - self.q(self.q1, s, c)).cpu().tolist()
        # a step is compared with the same step of the other plays of its scenario
        groups = [(u, w) for u, w in zip(buf["uid"], buf["order"])]
        mean = sum(ret) / len(ret)

        def rnd(x):
            return None if x is None else round(x, 4)

        return {"rows": len(ret),
                "q_mse": rnd(sum((x - y) ** 2 for x, y in zip(q, ret)) / len(ret)),
                "mse_of_predicting_the_mean": rnd(sum((y - mean) ** 2 for y in ret) / len(ret)),
                "correlation": rnd(correlation(q, ret)),
                "correlation_within_scenario": rnd(correlation(centred(q, groups),
                                                               centred(ret, groups))),
                "q_gain_over_clone": rnd(sum(gain) / len(gain)),
                "policy_shift_norm": rnd(float(d.norm(dim=-1).mean()))}


def subset(buf, rows):
    """The given rows of a buffer (whole episodes), with `next` renumbered."""
    import numpy as np
    rows = list(rows)
    where = {int(r): i for i, r in enumerate(rows)}
    out = {k: np.asarray(v)[rows] for k, v in buf.items()}
    out["next"] = np.array([where[int(x)] if x >= 0 else -1 for x in out["next"]],
                           dtype=np.int64)
    return out


def variance_split(values, groups):
    """Share of the variance of `values` that lies BETWEEN groups."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    total = sum((v - mean) ** 2 for v in values)
    within = sum(x * x for x in centred(values, groups))
    return round(1 - within / total, 4) if total > 1e-12 else None
