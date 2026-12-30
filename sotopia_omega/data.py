"""The CSA dataset: what the files are, how they are loaded, how they are split.

    python data.py              # verify the files and print the split
    python data.py --rebuild    # after replacing data/raw/: new manifest and split

This folder is self-contained: it keeps its own copy of the files below. Nothing outside
this folder is read.

Source: data_new.zip (December 2026), copied byte for byte into data/raw/:

    train.json   720    9 domains x 80
    val.json      45    the same 9 domains x 5
    test.json    335    the same 9 domains x 15 (eval_group "seen", 135)
                        2 held-out domains x 100 (eval_group "unseen", 200)

data/manifest.json holds the sha256 of each file; load_all() refuses to run on a file that
does not match. fingerprint() is one hash over the three; every run records it, and a run
made on other data is never resumed or read by a later step (runlog.py).

THE SPLIT is the dataset's own: train -> "train", val -> "valid", test -> "test_seen" and
"test_unseen" by eval_group. It is written out once as lists of scenario_id in
data/split.json, in file order, and read from there.

What each scenario holds beyond the previous version of this dataset (the same 1100
meetings): `decoy_facts`, the private facts that are only there to mislead; `c_f` (1-5) and
`c_f_reason` on every private fact, how far saying it would expose the owner's motive; and
an integer `uid`, kept here as `dataset_uid`. The decoys and c_f are part of the answer key
or the annotation: no prompt shows them.
"""
import argparse
import collections
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))        # this folder; nothing outside it is read
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MANIFEST = os.path.join(DATA_DIR, "manifest.json")
SPLIT_FILE = os.path.join(DATA_DIR, "split.json")

DATASET = "data_new"
FILES = ("train.json", "val.json", "test.json")
DOMAINS = ("defense", "education", "entertainment", "finance", "friends_family_informal",
           "healthcare", "informal_commerce_bargaining", "legal", "manufacturing",
           "software_technology", "workspace_interpersonal")
# Never trained on. The same two the main method holds out.
UNSEEN_DOMAINS = ("friends_family_informal", "informal_commerce_bargaining")
SPLITS = ("train", "valid", "test_seen", "test_unseen")
SIZES = {"train": 720, "valid": 45, "test_seen": 135, "test_unseen": 200}
# of data/split.json; the same in every folder of new_baselines/, checked by selftest.py
SPLIT_SHA256 = "6a54ad65ef3c1ceccc11ca80b33666dc294ea3c64de57454144e037ab16970c2"


def raw_path(name):
    return os.path.join(RAW_DIR, name)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _manifest():
    if not os.path.exists(MANIFEST):
        raise SystemExit("data/manifest.json is missing - copy the data/ folder again")
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)["files"]


def fingerprint():
    """One sha256 for the dataset: over the names and hashes in the manifest."""
    files = _manifest()
    text = "\n".join("%s %s" % (name, files[name]) for name in sorted(files))
    return hashlib.sha256(text.encode()).hexdigest()


def rebuild():
    """Write the manifest and the split from the files in data/raw/."""
    global _ALL, _IDS
    files = {name: _sha256(raw_path(name)) for name in FILES}
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"dataset": DATASET, "files": files}, f, indent=2)
    _ALL = _IDS = None
    load_all()
    with open(SPLIT_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_IDS, f, indent=1)


def _number(scenario_id):
    """healthcare_7 sorts before healthcare_70; plain string order would not."""
    tail = str(scenario_id).rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


_ALL = None
_IDS = None             # the split as the files themselves give it


def load_all():
    """Every scenario, sorted by domain and number, each with `uid` (= scenario_id, unique
    across the dataset) and `dataset_uid` (the integer uid in the files)."""
    global _ALL, _IDS
    if _ALL is not None:
        return _ALL
    expected = _manifest()
    rows, ids = [], {name: [] for name in SPLITS}
    for name in FILES:
        path = raw_path(name)
        if not os.path.exists(path):
            raise SystemExit("%s is missing - copy the data/ folder again" % path)
        if _sha256(path) != expected.get(name):
            raise SystemExit("%s does not match data/manifest.json (wrong or edited file)"
                             % path)
        with open(path, encoding="utf-8") as f:
            got = json.load(f)
        for s in got:
            if s["domain"] not in DOMAINS:
                raise SystemExit("%s: unknown domain %r" % (s["scenario_id"], s["domain"]))
            s["dataset_uid"], s["uid"] = s["uid"], s["scenario_id"]
            split = {"train.json": "train", "val.json": "valid"}.get(name)
            ids[split or "test_" + s["eval_group"]].append(s["uid"])
            rows.append(s)
    if len({s["uid"] for s in rows}) != len(rows):
        raise SystemExit("scenario_id is not unique across the dataset")
    rows.sort(key=lambda s: (DOMAINS.index(s["domain"]), _number(s["scenario_id"])))
    _ALL, _IDS = rows, ids
    return rows


def file_split():
    """The split as the three files give it; data/split.json has to say the same."""
    load_all()
    return {name: list(uids) for name, uids in _IDS.items()}


def split_ids():
    """The split as lists of uid, read from data/split.json."""
    if not os.path.exists(SPLIT_FILE):
        raise SystemExit("data/split.json is missing - copy the data/ folder again")
    with open(SPLIT_FILE, encoding="utf-8") as f:
        ids = json.load(f)
    if ids != file_split():
        raise SystemExit("data/split.json is not the split of the files in data/raw/")
    return ids


def load(split):
    """Scenarios of one split: train | valid | test_seen | test_unseen | test | all.
    Test scenarios carry eval_group = "seen" or "unseen"."""
    rows = load_all()
    if split == "all":
        return list(rows)
    ids = split_ids()
    by_uid = {s["uid"]: s for s in rows}
    names = ("test_seen", "test_unseen") if split == "test" else (split,)
    out = []
    for name in names:
        if name not in ids:
            raise SystemExit("unknown split %r" % split)
        for uid in ids[name]:
            s = by_uid[uid]
            if name.startswith("test_"):
                s["eval_group"] = name[5:]
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rebuild", action="store_true",
                    help="write the manifest and the split again from the files now in "
                         "data/raw/ (after replacing them on purpose)")
    args = ap.parse_args()
    if args.rebuild:
        rebuild()
    rows = load_all()
    ids = split_ids()
    print("%d scenarios, %d domains, dataset %s %s"
          % (len(rows), len(DOMAINS), DATASET, fingerprint()[:12]))
    by_uid = {s["uid"]: s for s in rows}
    for name in SPLITS:
        sizes = collections.Counter(by_uid[u]["num_agents"] for u in ids[name])
        doms = len({by_uid[u]["domain"] for u in ids[name]})
        print("  %-12s %4d scenarios  %2d domains  participants %s"
              % (name, len(ids[name]), doms, dict(sorted(sizes.items()))))


if __name__ == "__main__":
    main()
