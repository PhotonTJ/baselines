"""One PPDPP meeting: the planner picks an act at each free chair turn, the frozen language
model speaks it, the advisors answer, the critic turns the outcome into a reward.

A "step" is one planner decision and everything that follows from it until the planner is
asked again or the meeting ends - the same unit as a PPDPP step (system turn + user turn +
critic). When the turns that follow a decision run into the end of the meeting, the forced
settlement belongs to that step, so its reward covers the outcome.
"""
from common import meeting as meeting_mod
from ppdpp import prompts


def critic_reward(m, llm, args, use_llm=True):
    """PPDPP's reward for the meeting in its current state. -> (reward, detail)"""
    if m.settlement is None:
        if m.done:
            return prompts.REWARD_NO_DECISION, {"kind": "no decision recorded"}
        return prompts.REWARD_ONGOING, {"kind": "ongoing"}
    if not use_llm:
        return None, {"kind": "critic not run"}
    replies = llm.chat(prompts.critic(m.s, m.transcript),
                       max_tokens=args.critic_max_tokens,
                       temperature=args.critic_temperature, top_p=1.0, top_k=0,
                       n=args.critic_samples)
    values, labels = [], []
    for reply in replies:
        value, label = prompts.verdict_reward(reply)
        labels.append(label or "unreadable")
        if value is not None:
            values.append(value)
    # PPDPP: the mean of the readable verdicts, 0 if none was readable
    reward = sum(values) / len(values) if values else 0.0
    return reward, {"kind": "judged", "verdicts": labels, "replies": replies,
                    "readable": len(values)}


def run_episode(scenario, llm, args, mcfg, choose_act, use_critic=True):
    """choose_act(planner_state) -> (act or None, probabilities or None).
    act None = no instruction at all (the no-planner control).

    -> the meeting record, with record["ppdpp"] = {steps, rewards, ...}
    """
    m = meeting_mod.Meeting(scenario, llm, mcfg)
    steps = []
    while True:
        state = m.advance()
        if state == "done":
            break
        if state == "closing":                 # the chair's last possible turn
            m.chair_settle(act=prompts.SETTLING_ACT, chosen_by="environment")
            if steps:                          # outcome belongs to the last decision
                steps[-1]["reward"], steps[-1]["critic"] = critic_reward(
                    m, llm, args, use_critic)
            break
        view = prompts.planner_state(scenario, m.transcript)
        act, probs = choose_act(view)
        step = {"t": m.t + 1, "act": act, "probs": probs}
        if act == prompts.SETTLING_ACT:
            m.chair_settle(act=act, chosen_by="planner")
        else:
            m.chair_speak(prompts.ACTS[act] if act else None, act=act,
                          chosen_by="planner")
        if not m.done and m.advance() == "closing":
            m.chair_settle(act=prompts.SETTLING_ACT, chosen_by="environment")
        step["reward"], step["critic"] = critic_reward(m, llm, args, use_critic)
        steps.append(step)
        if m.done:
            break

    record = m.record()
    rewards = [s["reward"] for s in steps]
    final = rewards[-1] if rewards else None
    record["ppdpp"] = {
        "steps": steps,
        "acts": [s["act"] for s in steps],
        "rewards": rewards,
        "final_critic_reward": final,
        "episode_reward": sum(r for r in rewards if r is not None) if rewards else None,
    }
    return record
