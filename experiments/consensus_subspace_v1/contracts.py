"""Frozen inputs, sample plan and fingerprints for consensus_subspace_v1."""

import hashlib
import json
import unicodedata
from pathlib import Path

DATA = "40df0e26530dfcd44acffe93d94ae8a8193187f05e0f6070350efe8594a70f93"
IDS_FILE = "72342024150aa5770890f528a306e8a083971633b006cc6245050762ac5af6ff"
PLAN_PARENT = "552d5649fdbf89bbc8d3b43f1ad169d192a7340c8d701138827718824608f8f3"
PLAN_DERIVED = "df77e1559d0407b67007968518c4ce01b08861c251abbd82e2920776642110f7"
MODEL = "95cd8047010e50bf543bae0b8d97a7cf080c4baa230a2ea30a7f280ae31ca01e"

PREFIX = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n### Instruction:\n"
)
SUFFIX = "\n\n### Response: Let's think step by step."

ROLES = (("pool", 512), ("holdout", 256), ("reserved", 512))
STAGES = {
    "smoke32": dict(source="smoke", count=32, protocol="cons-v1-smoke32-fp16"),
    "collect": dict(source="derived", count=768, protocol="cons-v1-collect768-fp16"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def canonical(x):
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False))


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def derived_plan(path):
    """Verify the frozen parent list and derive pool/holdout/reserved in order."""
    if sha(path) != IDS_FILE:
        raise ValueError("Frozen id list fingerprint")
    plan = read(path)
    if set(plan) != {"smoke", "A", "B_reserved"}:
        raise ValueError("Unexpected parent partition")
    parent = plan["smoke"] + plan["A"] + plan["B_reserved"]
    if ([len(plan[k]) for k in ("smoke", "A", "B_reserved")] != [32, 64, 1280]
            or len(set(parent)) != len(parent) or canonical(plan) != PLAN_PARENT):
        raise ValueError("Parent partition or canonical hash")
    ids = plan["B_reserved"]
    out, start = {}, 0
    for role, size in ROLES:
        out[role] = ids[start:start + size]
        start += size
    if start != len(ids) or canonical(out) != PLAN_DERIVED:
        raise ValueError("Derived partition or canonical hash")
    return plan, out


def selected(stage, path):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    plan, derived = derived_plan(path)
    if STAGES[stage]["source"] == "smoke":
        order = list(plan["smoke"])
        roles = {"smoke": [0, len(order)]}
    else:
        order = derived["pool"] + derived["holdout"]
        roles = {"pool": [0, len(derived["pool"])],
                 "holdout": [len(derived["pool"]), len(order)]}
    if len(order) != STAGES[stage]["count"] or len(set(order)) != len(order):
        raise ValueError("Wrong stage order")
    return order, derived, roles


def encode(row, i, tokenizer):
    if (set(row) != {"source_index", "input", "instruction"} or row["input"] != ""
            or type(row["source_index"]) != int or row["source_index"] != i):
        raise ValueError(f"Unexpected input fields or index at {i}")
    text = row["instruction"]
    if (not isinstance(text, str) or not text.startswith(PREFIX) or not text.endswith(SUFFIX)
            or text.count(PREFIX) != 1 or text.count(SUFFIX) != 1):
        raise ValueError(f"Invalid boundaries at {i}")
    q = text[len(PREFIX):-len(SUFFIX)]
    key = " ".join(unicodedata.normalize("NFC", q).split())
    if not key or "### Response:" in q or "### Instruction:" in q:
        raise ValueError(f"Invalid question at {i}")
    ids = tokenizer.encode(q, add_special_tokens=False, padding=False, truncation=False)
    if not 2 <= len(ids) <= 2048 or set(tokenizer.all_special_ids).intersection(ids):
        raise ValueError(f"Invalid token sequence at {i}")
    return ids, dict(source_index=i, instruction_sha=digest(text), question_sha=digest(q),
                     key_sha=digest(key), token_sha=canonical(ids), tokens=len(ids),
                     targets=len(ids) - 1)


def inputs(path, tokenizer, order):
    if sha(path) != DATA:
        raise ValueError("Dataset fingerprint")
    rows, keys, tokens, lengths = {}, set(), set(), []
    with Path(path).open(encoding="utf8") as f:
        for i, line in enumerate(f):
            ids, meta = encode(json.loads(line), i, tokenizer)
            if meta["key_sha"] in keys or meta["token_sha"] in tokens:
                raise ValueError(f"Duplicate text/tokens at {i}")
            keys.add(meta["key_sha"])
            tokens.add(meta["token_sha"])
            lengths.append(len(ids))
            if i in order:
                rows[i] = (ids, meta)
    if len(lengths) != 5000 or (min(lengths), max(lengths)) != (12, 188):
        raise ValueError("Dataset count or length drift")
    return [rows[i] for i in order]


def snapshot(root, contract, versions):
    if canonical(contract) != MODEL or root.resolve() != Path(contract["path"]):
        raise ValueError("Model contract or path")
    if versions != contract["environment"]:
        raise ValueError(f"Environment mismatch {versions}")
    files = contract["files"]
    actual = {p.name for p in root.iterdir() if p.is_file()}
    if actual - set(files) - {"SHA256SUMS"}:
        raise ValueError("Unexpected snapshot files")
    for name, h in files.items():
        if sha(root / name) != h:
            raise ValueError("Changed snapshot file " + name)
    index = read(root / "model.safetensors.index.json")
    if set(index["weight_map"].values()) != {n for n in files if n.endswith(".safetensors")}:
        raise ValueError("Shard mismatch")
