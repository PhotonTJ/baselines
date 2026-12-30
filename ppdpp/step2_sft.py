"""STEP 2 of 4 - warm-start the planner on the labelled chair turns (supervised).

    python ppdpp/step2_sft.py --planner roberta-large --epochs 10 --lr 6e-6 --batch_size 8 --warmup_steps 400 --weight_decay 0.01 --seed 1

Cross-entropy on (meeting so far -> act), trained on the turns from TRAIN scenarios and
checked each epoch on the turns from VALID scenarios. The epoch with the best macro-F1 on
valid is the one kept. Hyperparameters are PPDPP's.

Reads  runs/step1_sft_data/<latest>/sft_data.json   (or --sft_data <run name>)
Writes runs/step2_sft/<run_name>/:
    planner/              the best checkpoint (what step 3 starts from)
    results.json          per-epoch loss / accuracy / macro-F1, per-act precision and
                          recall, confusion matrix, the majority-class reference
    predictions.json      every valid turn with its label, prediction and probabilities
    conversations.json    --probe_meetings valid meetings played by the meeting model with
                          the planner choosing the chair's acts greedily: once with the
                          planner before training, once with the kept checkpoint (the
                          critic is not called; the verifier's scores are in results.json
                          under "probes"). --probe_meetings 0 skips them (and the model).
    loss.png, valid_metrics.png, confusion_matrix.png, probes.png
"""
import collections
import json
import os

import config
from common import data, localmodel, metrics, runlog
from common import llm as llm_mod
from ppdpp import episode
from ppdpp import planner as planner_mod
from ppdpp import prompts


def probe(run, store, planner, scenarios, llm, args, mcfg, tag):
    """The planner (greedy) chairing valid meetings. -> the verifier's summary."""
    records = []

    def one(scenario):
        record = episode.run_episode(scenario, llm, args, mcfg,
                                     choose_act=lambda view: planner.select(view, greedy=True),
                                     use_critic=False)
        record["key"], record["eval_tag"] = "%s/%s" % (tag, scenario["uid"]), tag
        return record

    def finished(scenario, record):
        store.add(record)
        records.append(record)

    localmodel.run_jobs(
        scenarios, one, localmodel.workers(args.workers, llm), finished,
        lambda s: runlog.set_seed(runlog.episode_seed(args.seed, "valid", s["uid"])))
    summary = metrics.summarise(records)["total"]
    summary["acts"] = dict(collections.Counter(a for r in records for a in r["ppdpp"]["acts"]))
    run.log("probe %s: pass rate %.3f, solved %.3f on %d valid meetings; acts %s"
            % (tag, summary["pass_rate"], summary["solved"], len(records), summary["acts"]))
    return summary


def classification_report(acts, labels, probs):
    preds = [acts[p.index(max(p))] for p in probs]
    matrix = [[0] * len(acts) for _ in acts]
    for y, p in zip(labels, preds):
        matrix[acts.index(y)][acts.index(p)] += 1
    per_act, f1s = {}, []
    for i, act in enumerate(acts):
        tp = matrix[i][i]
        predicted = sum(row[i] for row in matrix)
        actual = sum(matrix[i])
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_act[act] = {"precision": round(precision, 4), "recall": round(recall, 4),
                        "f1": round(f1, 4), "support": actual, "predicted": predicted}
        if actual:
            f1s.append(f1)                     # macro-F1 over acts that occur in valid
    n = max(1, len(labels))
    return {"accuracy": round(sum(y == p for y, p in zip(labels, preds)) / n, 4),
            "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
            "per_act": per_act, "confusion_matrix": matrix, "predictions": preds}


def main():
    ap = config.parser(__doc__.split("\n\n")[0], planner=True, critic=True)
    g = ap.add_argument_group("step 2 (PPDPP's warm-start settings)")
    g.add_argument("--sft_data", default="latest", help="a step-1 run name, or 'latest'")
    g.add_argument("--epochs", type=int, default=10, help="PPDPP: 10")
    g.add_argument("--lr", type=float, default=6e-6, help="PPDPP: 6e-6")
    g.add_argument("--batch_size", type=int, default=8,
                   help="PPDPP: 2 per GPU on 3 GPUs = 6")
    g.add_argument("--warmup_steps", type=int, default=400, help="PPDPP: 400")
    g.add_argument("--weight_decay", type=float, default=0.01, help="PPDPP: 0.01")
    g.add_argument("--max_grad_norm", type=float, default=1.0, help="PPDPP: 1.0")
    g.add_argument("--probe_meetings", type=int, default=10,
                   help="valid meetings played before and after training and saved to "
                        "conversations.json (0 = none, and no meeting model is loaded)")
    args = ap.parse_args()

    source = runlog.find_run(config.HERE, "step1_sft_data", args.sft_data, "sft_data.json")
    cfg = config.as_dict(args)
    cfg["sft_data_run"] = os.path.basename(source)
    run = runlog.Run(config.HERE, "step2_sft", args.run_name, cfg, resume_ok=False)
    runlog.set_seed(args.seed)

    with open(os.path.join(source, "sft_data.json"), encoding="utf-8") as f:
        rows = json.load(f)
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "valid"]
    if args.limit:
        train, valid = train[:args.limit], valid[:args.limit]
    acts = prompts.ACT_NAMES
    run.log("step 2: %d train turns, %d valid turns, planner %s, data from %s"
            % (len(train), len(valid), args.planner, source))
    if not train or not valid:
        raise SystemExit("step 1 produced no train or no valid turns")

    planner = planner_mod.make_planner(args, acts)
    store = runlog.Conversations(run)
    probes, probe_llm = {}, None
    probe_scen = data.load("valid")[:args.probe_meetings] if args.probe_meetings else []
    if probe_scen:
        probe_llm = llm_mod.make_llm(args.llm, args.llm_dtype, args.llm_device_map,
                                     reserve=14)       # GB: the planner trains beside it
        probes["before_sft"] = probe(run, store, planner, probe_scen, probe_llm, args,
                                     config.meeting_config(args), "before_sft")
    history, best = [], {"macro_f1": -1.0}
    valid_labels = [r["act"] for r in valid]

    def on_epoch(epoch, train_loss, valid_loss, valid_probs):
        report = classification_report(acts, valid_labels, valid_probs)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                        "valid_loss": round(valid_loss, 5),
                        "valid_accuracy": report["accuracy"],
                        "valid_macro_f1": report["macro_f1"]})
        better = (report["macro_f1"], -valid_loss) > (best["macro_f1"],
                                                      -best.get("valid_loss", 1e9))
        if better:
            best.update(epoch=epoch, valid_loss=valid_loss, probs=valid_probs, **report)
            planner.save(run.path("planner"))
        run.log("epoch %2d  train loss %.4f  valid loss %.4f  acc %.3f  macro-F1 %.3f%s"
                % (epoch, train_loss, valid_loss, report["accuracy"], report["macro_f1"],
                   "   <- best, saved" if better else ""))

    step_losses = planner.sft(train, valid, {
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
        "warmup_steps": args.warmup_steps, "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm, "seed": args.seed}, on_epoch)

    if probe_scen:
        planner.load(run.path("planner"))                     # the kept checkpoint
        probes["after_sft"] = probe(run, store, planner, probe_scen, probe_llm, args,
                                    config.meeting_config(args), "after_sft")
        runlog.plot_bars(run.path("probes.png"),
                         "Probe meetings (%d valid), planner before and after training"
                         % len(probe_scen), "score", list(probes),
                         {c: [probes[k][c] or 0.0 for k in probes]
                          for c in ("pass_rate", "solved")})
    store.finalise()
    train_counts = collections.Counter(r["act"] for r in train)
    valid_counts = collections.Counter(valid_labels)
    majority = train_counts.most_common(1)[0][0]
    warnings = []
    never = [a for a in acts if best["per_act"][a]["predicted"] == 0]
    if never:
        warnings.append("the warm-started planner never predicts %s on valid; RL starts "
                        "from a planner that will rarely try those acts" % never)
    majority_acc = valid_counts[majority] / len(valid)
    if best["accuracy"] <= majority_acc + 1e-9:
        warnings.append("valid accuracy %.3f is no better than always answering '%s' "
                        "(%.3f): the planner learned the label frequencies, not the "
                        "meeting" % (best["accuracy"], majority, majority_acc))

    results = {
        "best_epoch": best["epoch"],
        "valid_accuracy": best["accuracy"], "valid_macro_f1": best["macro_f1"],
        "valid_loss": round(best["valid_loss"], 5),
        "majority_class": majority, "majority_class_valid_accuracy": round(majority_acc, 4),
        "per_act": best["per_act"], "acts": acts,
        "confusion_matrix_rows_true_cols_predicted": best["confusion_matrix"],
        "label_counts": {"train": dict(train_counts), "valid": dict(valid_counts)},
        "history": history, "train_loss_per_step": [round(x, 5) for x in step_losses],
        "probes": {"n_meetings": len(probe_scen), "rows": probes,
                   "note": "a sanity check on a few valid meetings, not a result"},
        "warnings": warnings,
    }
    run.save_json("predictions.json", [
        {"uid": r["uid"], "t": r["t"], "utterance": r["utterance"], "label": r["act"],
         "predicted": p, "probs": dict(zip(acts, [round(x, 4) for x in pr]))}
        for r, p, pr in zip(valid, best["predictions"], best["probs"])])
    epochs = [h["epoch"] for h in history]
    runlog.plot_lines(run.path("loss.png"), "Planner warm start: loss", "epoch", "loss",
                      {"train": (epochs, [h["train_loss"] for h in history]),
                       "valid": (epochs, [h["valid_loss"] for h in history])})
    runlog.plot_lines(run.path("valid_metrics.png"), "Planner warm start: valid", "epoch",
                      "score", {"accuracy": (epochs, [h["valid_accuracy"] for h in history]),
                                "macro-F1": (epochs, [h["valid_macro_f1"] for h in history])})
    runlog.plot_matrix(run.path("confusion_matrix.png"),
                       "Valid confusion matrix (epoch %d)" % best["epoch"], acts,
                       best["confusion_matrix"])
    run.save_json("results.json", results)

    run.log("\nbest epoch %d: valid accuracy %.3f (majority class %.3f), macro-F1 %.3f"
            % (best["epoch"], best["accuracy"], majority_acc, best["macro_f1"]))
    for w in warnings:
        run.log("WARNING: " + w)
    run.log("\nstep 2 done -> %s" % run.dir)
    run.log("next: python ppdpp/step3_rl.py")


if __name__ == "__main__":
    main()
