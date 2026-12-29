"""Frozen inputs, sample plan and prompt encoding for the Llama-3.2-3B replication.

与 consensus_subspace_v2（Qwen2.5-3B-Instruct / gsm8k_5k）同一套采集与分析，只替换模型侧
的冻结输入：提示词按冻结 TLM 基线的 llama3 模板渲染（无 system 段），token 指纹逐题核对。
"""
import hashlib
import json

MAX_INPUT = 4096
STOP_IDS = (128008, 128009)
PAD_ID = 128009
PREFIX_TOKENS = 80

DATASET = "/data/chuwenjing/tta_offline/tlm_inputs_v1/gsm8k_5k/inputs.jsonl"
DATASET_SHA = "40df0e26530dfcd44acffe93d94ae8a8193187f05e0f6070350efe8594a70f93"
MODEL = "/data/chuwenjing/models/Llama-3.2-3B-Instruct"
CONTRACT = "/data/chuwenjing/results/tlm/llama3b__gsm8k_5k/model_contract.json"
CONTRACT_SHA = "4536b79d77bcc3eba3fc9e57a2de7dda6b39d0578a485466bfe0e0c2e1748ba6"
INPUT_TOKENS = "/data/chuwenjing/results/tlm/llama3b__gsm8k_5k/input_tokens.json"
INPUT_TOKENS_SHA = "63cc6cc694aa23259110a9c981b6870eb37b92dd8b2ed8b375243854befa2df0"
ADAPTATION = "/data/chuwenjing/results/tlm/llama3b__gsm8k_5k/adaptation.json"
ADAPTATION_SHA = "d2f2da57ee79d4f7a10b9931ab3f38407f05376c93051a8f087b23fec08f131d"
MILESTONE = "/data/chuwenjing/results/tlm/llama3b__gsm8k_5k/trainer/milestones/step-2500/adapter_model.safetensors"
MILESTONE_SHA = "d4be8be29daf13e71c0c8bd49faad0dd171d6fe4b41d1f816ac911d55379f923"
MILESTONE_STEP = 2500

# step-2500 之前的访问记录取前 2510 条，边界附近的题一律排除
SEEN_PREFIX = 2510

ROLES = (("pool", 512), ("holdout", 256), ("extra", 384))
BATCH = 2
BATCH64_BLOCK = 64

LOSSES = ("input", "prefix")

# 28 层 × (q_proj, v_proj) × (lora_A, lora_B)
EXPECTED_TRAINABLE = 112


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
    text = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            + content + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    return list(tokenizer.encode(text, add_special_tokens=False))


def encode_input(record, tokenizer, max_input=MAX_INPUT):
    original = prompt_text(record)
    ids = _render(original, tokenizer)
    original_length = len(ids)
    if original_length > max_input:
        content_ids = tokenizer.encode(original, add_special_tokens=False)
        while len(ids) > max_input:
            content_ids = content_ids[:-max(1, len(ids) - max_input)]
            if not content_ids:
                raise ValueError("Prompt budget too small for the llama3 template")
            ids = _render(tokenizer.decode(content_ids, skip_special_tokens=False), tokenizer)
    return ids, {
        "original_prompt_tokens": original_length,
        "used_prompt_tokens": len(ids),
        "input_truncated": original_length > len(ids),
        "original_prompt_sha256": sha256_text(original),
        "token_sha256": token_sha256(ids),
    }


def encode_verified(record, token_meta, tokenizer):
    ids, meta = encode_input(record, tokenizer)
    if token_meta is not None:
        if meta["token_sha256"] != token_meta["token_sha256"]:
            raise ValueError("token_sha256 mismatch at source_index %d" % record["source_index"])
        if meta["used_prompt_tokens"] != token_meta["used_prompt_tokens"]:
            raise ValueError("token length mismatch at source_index %d" % record["source_index"])
    return ids, meta


def derive_plan():
    """返回 {role: [source_index...]}，按冻结哈希确定性抽样；pool → holdout → extra。"""
    adaptation = load_json(ADAPTATION, ADAPTATION_SHA)
    records = load_records()
    recorded = {row["source_index"]: row for row in
                load_json(INPUT_TOKENS, INPUT_TOKENS_SHA)["records"]}
    if len(adaptation) != 5000 or len(recorded) != 5000 or len(records) != 5000:
        raise ValueError("Expected 5000 questions in every frozen input")

    seen = {entry["source_index"] for entry in adaptation[:SEEN_PREFIX]}
    if len(seen) != SEEN_PREFIX:
        raise ValueError("Adaptation visits are not unique")
    eligible = [i for i in sorted(records) if i not in seen]
    total = sum(size for _, size in ROLES)
    if len(eligible) < total:
        raise ValueError("Not enough unseen questions: %d < %d" % (len(eligible), total))

    seed = int(hashlib.sha256(
        ("subspace-transfer-llama|%s|%s" % (ADAPTATION_SHA, DATASET_SHA)).encode("utf-8")).hexdigest()[:16], 16)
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
        "roles": dict(ROLES),
        "batch": BATCH,
        "sources": {
            "dataset": [DATASET, DATASET_SHA],
            "adaptation": [ADAPTATION, ADAPTATION_SHA],
            "input_tokens": [INPUT_TOKENS, INPUT_TOKENS_SHA],
            "milestone": [MILESTONE, MILESTONE_SHA],
        },
    }
    return plan, plan_meta, records, recorded


def role_batches(plan):
    out = []
    for role, ids in plan.items():
        if len(ids) % BATCH:
            raise ValueError("Role %s size is not a multiple of %d" % (role, BATCH))
        for start in range(0, len(ids), BATCH):
            out.append((role, start // BATCH, ids[start:start + BATCH]))
    return out


def all_questions(plan):
    rows = []
    for role, ids in plan.items():
        for position, source_index in enumerate(ids):
            rows.append({"role": role, "position": position, "source_index": source_index,
                         "batch": position // BATCH})
    return rows
