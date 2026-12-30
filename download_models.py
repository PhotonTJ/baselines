"""Download the models the baselines use. Run it once on a new machine, before anything else.

    python download_models.py                 all of them, about 37 GB
    python download_models.py --only qwen3-8b roberta-large
    python download_models.py --list          what is here and what is missing

They go to MODELS_DIR (environment variable; default /workspace/models), where every step
looks for them (common/localmodel.py). The steps themselves never download, so two jobs
cannot start the same download and a run cannot stop half way for the network. Each model is
fixed to one revision, so every machine gets the same weights. All are public: no token.

A model is downloaded to <name>.partial and renamed when every file has its full size. If the
connection breaks, run the same command again: it goes on where it stopped.
"""
import argparse
import json
import os
import shutil

for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):       # read when the hub is imported
    os.environ.pop(_v, None)

from common import localmodel

# id -> (repository, revision, GB, who needs it)
MODELS = {
    "Qwen/Qwen3-8B": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", 16.4,
                      "every baseline"),
    "Qwen/Qwen3.5-9B": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 19.4,
                        "SOTOPIA-Omega, the expert of step 1"),
    "roberta-large": ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59",
                      1.4, "PPDPP, the planner"),
    "sentence-transformers/all-MiniLM-L6-v2": (
        "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        0.1, "SOTOPIA-Omega, the S_div column"),
}
FILES = ["*.json", "*.txt", "*.jinja", "model*.safetensors", "LICENSE"]
SIZES = "download.json"             # written last: the revision and the size of every file


def short(model):
    return model.split("/")[-1]


def problems(folder):
    """What is wrong with a model folder. [] = complete, as far as it can be told."""
    if not os.path.exists(os.path.join(folder, "config.json")):
        return ["not here"]
    want = set()
    for f in os.listdir(folder):                # a folder this script did not make
        if f.endswith(".safetensors.index.json"):
            with open(os.path.join(folder, f), encoding="utf-8") as fh:
                want |= set(json.load(fh)["weight_map"].values())
    sizes = {f: None for f in want}
    if os.path.exists(os.path.join(folder, SIZES)):
        with open(os.path.join(folder, SIZES), encoding="utf-8") as fh:
            sizes.update(json.load(fh)["files"])
    bad = []
    for f, size in sizes.items():
        path = os.path.join(folder, f)
        if not os.path.exists(path):
            bad.append("%s is missing" % f)
        elif size is not None and os.path.getsize(path) != size:
            bad.append("%s has %d bytes instead of %d" % (f, os.path.getsize(path), size))
    if not sizes and not any(f.endswith((".safetensors", ".bin")) for f in os.listdir(folder)):
        bad.append("no weights")
    return bad


def missing(models=MODELS):
    """The models that a step would not find, or would find incomplete."""
    return [m for m in models if problems(localmodel.find(m))]


def download(model, root):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import filter_repo_objects
    repo, revision, _, _ = MODELS[model]
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    sizes = {f: sizes[f] for f in filter_repo_objects(sizes, allow_patterns=FILES)}
    final = os.path.join(root, short(model))
    part = final + ".partial"
    if os.path.isdir(final):
        raise SystemExit("%s is there but incomplete (%s). Move it away, then run this again."
                         % (final, "; ".join(problems(final)[:3])))
    snapshot_download(repo, revision=revision, local_dir=part, allow_patterns=FILES)
    with open(os.path.join(part, SIZES), "w", encoding="utf-8") as f:
        json.dump({"repository": repo, "revision": revision, "files": sizes}, f, indent=1)
    bad = problems(part)
    if bad:
        raise SystemExit("%s: %s. Run the same command again." % (model, "; ".join(bad[:3])))
    os.rename(part, final)
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=[], metavar="MODEL",
                    help="some of: " + ", ".join(short(m) for m in MODELS))
    ap.add_argument("--list", action="store_true", help="show what is here and stop")
    args = ap.parse_args()
    names = {short(m).lower(): m for m in MODELS}
    unknown = [o for o in args.only if short(o).lower() not in names]
    if unknown:
        raise SystemExit("--only %s: choose from %s" % (" ".join(unknown), " ".join(names)))
    models = [names[short(o).lower()] for o in args.only] or list(MODELS)
    todo = missing(models)
    for m in models:
        print("%-24s %5.1f GB  %-38s %s" % (short(m), MODELS[m][2], MODELS[m][3],
                                           "missing" if m in todo else localmodel.find(m)))
    if args.list or not todo:
        return
    root = os.environ.get("MODELS_DIR", localmodel.DEFAULT_MODELS_DIR).split(os.pathsep)[0]
    os.makedirs(root, exist_ok=True)
    need, free = sum(MODELS[m][2] for m in todo), shutil.disk_usage(root).free / 1e9
    print("\nto %s: %.0f GB to download, %.0f GB free" % (root, need, free), flush=True)
    if free < need + 2:
        raise SystemExit("not enough disk space. Set MODELS_DIR to a larger disk.")
    for m in todo:
        print("\n%s" % m, flush=True)
        print("done: " + download(m, root), flush=True)
    print("\nall models are here")


if __name__ == "__main__":
    main()
