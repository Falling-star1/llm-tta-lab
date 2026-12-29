"""Frozen inputs, sample plan and prompt encoding for consensus_subspace_v2.

采集口径（详见 PROTOCOL.md）：
* 题目文本编码与冻结 TLM 基线逐 token 一致（ChatML + Qwen 默认系统提示），
  由 input_tokens.json 的 token_sha256 逐题校验（编码不符即硬失败）。
* θ_t 取冻结 TLM 基线 step-2500 的适配器状态；采集题目一律排除该状态之前
  已被访问过的问题，保证每道被采集的题对新状态都是"没见过"的。
"""
import hashlib
import json

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MAX_INPUT = 4096
STOP_IDS = (151645,)
PAD_ID = 151643
PREFIX_TOKENS = 80

DATASET = "/data/chuwenjing/tta_offline/tlm_inputs_v1/gsm8k_5k/inputs.jsonl"
DATASET_SHA = "40df0e26530dfcd44acffe93d94ae8a8193187f05e0f6070350efe8594a70f93"
MODEL = "/data/chuwenjing/models/Qwen2.5-3B-Instruct"
CONTRACT = "/data/chuwenjing/lab/requests/gs1-smoke32-20261223-27-01/model_contract.json"
CONTRACT_SHA = "92446d9d4e80331d11b66da2e224cbc36c2e5a87bd60968534153d055e3540ba"
IDS = "/data/chuwenjing/lab/requests/gs1-smoke32-20261223-27-01/candidate_ids.json"
IDS_SHA = "72342024150aa5770890f528a306e8a083971633b006cc6245050762ac5af6ff"
INPUT_TOKENS = "/data/chuwenjing/results/tlm/qwen3b__gsm8k_5k/input_tokens.json"
INPUT_TOKENS_SHA = "05561107d1c028c7f6917cd04cdca7de0408d3752d1e73e3c8b34285274978d3"
ADAPTATION = "/data/chuwenjing/results/tlm/qwen3b__gsm8k_5k/adaptation.json"
ADAPTATION_SHA = "17508434557886b6229e9a959bab7854c21fa52e1e2c871f27006f6e6779a713"
MILESTONE = "/data/chuwenjing/results/tlm/qwen3b__gsm8k_5k/trainer/milestones/step-2500/adapter_model.safetensors"
MILESTONE_SHA = "e73f3b65301e8f66a656195e4d4b099e653d42a75784d42869a8eb8cb455cc65"
MILESTONE_STEP = 2500

# 安全余量：step-2500 之前的访问记录取前 2510 条，边界附近的题一律排除
SEEN_PREFIX = 2510

# 角色与规模（题数）：批 2 批梯度数 = 题数 / 2
ROLES = (("pool", 512), ("holdout", 256), ("extra", 384))
BATCH = 2
BATCH64_BLOCK = 64

LOSSES = ("input", "prefix")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def token_sha256(ids):
    """与冻结 input_tokens.py 完全一致的 token 指纹。"""
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode("utf-8")).hexdigest()


def require_sha(path, expected):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError("sha256 mismatch for %s: %s != %s" % (path, actual, expected))
    return actual


def load_json(path, expected_sha):
    require_sha(path, expected_sha)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_records(path=DATASET, expected_sha=DATASET_SHA):
    require_sha(path, expected_sha)
    records = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if set(row) != {"source_index", "instruction", "input"}:
                raise ValueError("Input record requires exactly source_index, instruction, input")
            records[row["source_index"]] = row
    return records


def prompt_text(record):
    return record["instruction"] + ("\n" + record["input"] if record["input"] else "")


def _render(content, tokenizer):
    text = ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
            "<|im_start|>user\n" + content + "<|im_end|>\n"
            "<|im_start|>assistant\n")
    return list(tokenizer.encode(text, add_special_tokens=False))


def encode_input(record, tokenizer, max_input=MAX_INPUT):
    """与冻结 input_tokens.encode_input 同口径（含尾部裁剪循环），逐 token 一致。"""
    original = prompt_text(record)
    ids = _render(original, tokenizer)
    original_length = len(ids)
    if original_length > max_input:
        content_ids = tokenizer.encode(original, add_special_tokens=False)
        while len(ids) > max_input:
            content_ids = content_ids[:-max(1, len(ids) - max_input)]
            if not content_ids:
                raise ValueError("Prompt budget too small for the TLM template")
            ids = _render(tokenizer.decode(content_ids, skip_special_tokens=False), tokenizer)
    return ids, {
        "original_prompt_tokens": original_length,
        "used_prompt_tokens": len(ids),
        "input_truncated": original_length > len(ids),
        "original_prompt_sha256": sha256_text(original),
        "token_sha256": token_sha256(ids),
    }


def encode_verified(record, token_meta, tokenizer):
    """编码并核对冻结 token 指纹，不一致直接报错。"""
    ids, meta = encode_input(record, tokenizer)
    if token_meta is not None:
        if meta["token_sha256"] != token_meta["token_sha256"]:
            raise ValueError("token_sha256 mismatch at source_index %d" % record["source_index"])
        if meta["used_prompt_tokens"] != token_meta["used_prompt_tokens"]:
            raise ValueError("token length mismatch at source_index %d" % record["source_index"])
    return ids, meta


def derive_plan():
    """返回 {role: [source_index...]}，按冻结哈希确定性抽样。"""
    candidate = load_json(IDS, IDS_SHA)
    adaptation = load_json(ADAPTATION, ADAPTATION_SHA)
    records = load_records()
    recorded = {row["source_index"]: row for row in
                load_json(INPUT_TOKENS, INPUT_TOKENS_SHA)["records"]}
    if len(adaptation) != 5000 or len(recorded) != 5000 or len(records) != 5000:
        raise ValueError("Expected 5000 questions in every frozen input")

    seen = {entry["source_index"] for entry in adaptation[:SEEN_PREFIX]}
    if len(seen) != SEEN_PREFIX:
        raise ValueError("Adaptation visits are not unique")
    excluded = set(candidate["smoke"]) | set(candidate["A"])
    eligible = [i for i in sorted(records) if i not in seen and i not in excluded]
    total = sum(size for _, size in ROLES)
    if len(eligible) < total:
        raise ValueError("Not enough unseen questions: %d < %d" % (len(eligible), total))

    seed = int(hashlib.sha256(
        ("consensus-v2-plan|%s|%s" % (ADAPTATION_SHA, IDS_SHA)).encode("utf-8")).hexdigest()[:16], 16)
    import numpy as np
    order = np.random.default_rng(seed).permutation(len(eligible))
    plan, cursor = {}, 0
    for role, size in ROLES:
        plan[role] = [eligible[int(k)] for k in order[cursor:cursor + size]]
        cursor += size
    plan_meta = {
        "eligible": len(eligible),
        "seen_prefix": SEEN_PREFIX,
        "plan_seed": seed,
        "excluded_smoke_A": len(excluded),
        "roles": dict(ROLES),
        "batch": BATCH,
        "sources": {
            "dataset": [DATASET, DATASET_SHA],
            "candidate_ids": [IDS, IDS_SHA],
            "adaptation": [ADAPTATION, ADAPTATION_SHA],
            "input_tokens": [INPUT_TOKENS, INPUT_TOKENS_SHA],
            "milestone": [MILESTONE, MILESTONE_SHA],
        },
    }
    return plan, plan_meta, records, recorded


def role_batches(plan):
    """每个角色的题按给定顺序两两成批（批梯度 = 两题梯度的算术平均）。"""
    out = []
    for role, ids in plan.items():
        if len(ids) % BATCH:
            raise ValueError("Role %s size is not a multiple of %d" % (role, BATCH))
        for start in range(0, len(ids), BATCH):
            out.append((role, start // BATCH, ids[start:start + BATCH]))
    return out


def all_questions(plan):
    """采集顺序：pool → holdout → extra，逐题记录。"""
    rows = []
    for role, ids in plan.items():
        for position, source_index in enumerate(ids):
            rows.append({"role": role, "position": position, "source_index": source_index,
                         "batch": position // BATCH})
    return rows
