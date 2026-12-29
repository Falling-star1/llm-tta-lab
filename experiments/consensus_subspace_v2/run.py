"""consensus_subspace_v2 执行入口：plan / smoke / collect / collect64 / analyze。"""
import argparse
import json
import os
import time

import numpy as np

import capture
import contracts

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE_QUESTIONS = 8


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, sort_keys=True)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def memmap(path, rows, cols):
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, cols))


def a_block_mask(layout):
    mask = np.zeros(layout["total"], dtype=bool)
    for block in layout["blocks"]:
        if block["kind"] == "A":
            mask[block["offset"]:block["offset"] + block["numel"]] = True
    return mask


def plan_rows():
    plan, meta, records, recorded = contracts.derive_plan()
    return plan, meta, records, recorded, contracts.all_questions(plan)


def manual_ce_check(model, prompt_ids, prefix_ids):
    """用 float64 逐行 log-softmax 手算两个损失，作为交叉熵实现与掩码的对照。"""
    import torch
    seq = torch.tensor([prompt_ids + prefix_ids], dtype=torch.long, device=capture.DEVICE)
    with torch.no_grad():
        logits = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False).logits
    length, width = len(prompt_ids), len(prefix_ids)
    mask = capture.prefix_mask(prefix_ids)
    offset = length - 1
    rows = list(range(offset)) + [offset + j for j in range(width) if mask[j]]
    targets = [int(seq[0, j + 1]) for j in range(offset)] + [t for t, keep in zip(prefix_ids, mask) if keep]
    picked = logits[0][torch.tensor(rows, device=capture.DEVICE)].double()
    values = torch.log_softmax(picked, dim=-1).gather(
        1, torch.tensor(targets, device=capture.DEVICE).unsqueeze(1)).squeeze(1)
    return {"input_ce": float(-values[:offset].mean()), "prefix_ce": float(-values[offset:].mean())}


def stage_plan(out):
    tokenizer = capture.load_tokenizer()
    _, meta, records, recorded, rows = plan_rows()
    lengths, truncated = [], 0
    for row in rows:
        ids, enc = contracts.encode_verified(records[row["source_index"]], recorded[row["source_index"]], tokenizer)
        lengths.append(len(ids))
        truncated += int(enc["input_truncated"])
    write_json(os.path.join(out, "plan.json"), {
        "meta": meta, "questions": rows,
        "encoding": {"checked": len(rows), "token_sha_match": len(rows),
                     "max_prompt_tokens": int(max(lengths)), "truncated": truncated},
    })
    print("[plan] %d questions, token_sha verified, max prompt %d tokens, truncated %d"
          % (len(rows), max(lengths), truncated))
    return 0


def stage_smoke(out):
    capture.setup()
    tokenizer = capture.load_tokenizer()
    model = capture.attach_lora(capture.load_model())
    layout = capture.layout_of(model)
    params = [p for _, p in capture.trainable(model)]
    mask_a = a_block_mask(layout)
    _, _, records, recorded, rows = plan_rows()
    adaptation = contracts.load_json(contracts.ADAPTATION, contracts.ADAPTATION_SHA)
    base_ce = {e["source_index"]: e["base_ce"] for e in adaptation}

    report = {"layout": {"total": layout["total"], "sizes": layout["sizes"]}, "states": {}}
    for state in ("source", "milestone"):
        if state == "milestone":
            report["milestone_tensors"] = capture.load_milestone(model)
        entries, t_gen, t_bwd = [], 0.0, 0.0
        for row in rows[:SMOKE_QUESTIONS]:
            record, meta = records[row["source_index"]], recorded[row["source_index"]]
            ids, enc = contracts.encode_verified(record, meta, tokenizer)
            t0 = time.time()
            prefix = capture.generate_prefix(model, ids)
            t1 = time.time()
            res = capture.question_grads(model, params, ids, prefix)
            t2 = time.time()
            t_gen += t1 - t0
            t_bwd += t2 - t1
            g_in, g_pre = res["grads"]["input"], res["grads"]["prefix"]
            entries.append({
                "source_index": row["source_index"], "prompt_tokens": len(ids),
                "prefix_tokens": res["prefix_tokens"], "valid_prefix_tokens": res["valid_prefix_tokens"],
                "input_ce": res["input_ce"], "prefix_ce": res["prefix_ce"], "token_sha256": enc["token_sha256"],
                "base_ce_frozen": base_ce[row["source_index"]],
                "ce_rel_err": abs(res["input_ce"] - base_ce[row["source_index"]]) / base_ce[row["source_index"]],
                "max_abs_a_input": float(np.abs(g_in[mask_a]).max()),
                "max_abs_a_prefix": float(np.abs(g_pre[mask_a]).max()),
                "max_abs_b_input": float(np.abs(g_in[~mask_a]).max()),
                "finite": bool(np.isfinite(g_in).all() and np.isfinite(g_pre).all()),
                "prefix_head": prefix[:8],
            })
        if state == "source":
            row = rows[0]
            ids, _ = contracts.encode_verified(records[row["source_index"]], recorded[row["source_index"]], tokenizer)
            prefix = capture.generate_prefix(model, ids)
            first = capture.question_grads(model, params, ids, prefix)
            again = capture.question_grads(model, params, ids, prefix)
            manual = manual_ce_check(model, ids, prefix)
            report["repeat_check"] = {
                "input_ce_diff": abs(again["input_ce"] - first["input_ce"]),
                "prefix_ce_diff": abs(again["prefix_ce"] - first["prefix_ce"]),
                "max_abs_diff_input_grad": float(np.abs(again["grads"]["input"] - first["grads"]["input"]).max()),
                "max_abs_diff_prefix_grad": float(np.abs(again["grads"]["prefix"] - first["grads"]["prefix"]).max()),
                "manual_input_ce": manual["input_ce"], "manual_prefix_ce": manual["prefix_ce"],
                "manual_gap_input": abs(manual["input_ce"] - entries[0]["input_ce"]),
                "manual_gap_prefix": abs(manual["prefix_ce"] - entries[0]["prefix_ce"]),
            }
        report["states"][state] = {
            "entries": entries,
            "seconds_generate": t_gen, "seconds_backward": t_bwd,
            "max_ce_rel_err": max(e["ce_rel_err"] for e in entries),
            "max_abs_a_input": max(e["max_abs_a_input"] for e in entries),
            "max_abs_a_prefix": max(e["max_abs_a_prefix"] for e in entries),
            "peak_memory_mib": round(__import__("torch").cuda.max_memory_allocated() / 2 ** 20, 1),
        }
        print("[smoke] state=%s done: gen %.2fs/q, bwd %.2fs/q, peak %.0f MiB"
              % (state, t_gen / SMOKE_QUESTIONS, t_bwd / SMOKE_QUESTIONS,
                 report["states"][state]["peak_memory_mib"]))
    write_json(os.path.join(out, "smoke.json"), report)
    return 0


def stage_collect(out, state):
    capture.setup()
    tokenizer = capture.load_tokenizer()
    model = capture.attach_lora(capture.load_model())
    if state == "milestone":
        capture.load_milestone(model)
    layout = capture.layout_of(model)
    params = [p for _, p in capture.trainable(model)]
    mask_a = a_block_mask(layout)
    _, meta, records, recorded, rows = plan_rows()
    total = len(rows)
    dim = layout["total"]
    os.makedirs(out, exist_ok=True)
    grads = {loss: memmap(os.path.join(out, "grads_%s.npy" % loss), total, dim) for loss in contracts.LOSSES}
    write_json(os.path.join(out, "layout.json"), layout)
    write_json(os.path.join(out, "plan_meta.json"), meta)

    started = time.time()
    with open(os.path.join(out, "records.jsonl"), "w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            ids, enc = contracts.encode_verified(records[row["source_index"]], recorded[row["source_index"]],
                                                 tokenizer)
            t0 = time.time()
            prefix = capture.generate_prefix(model, ids)
            t1 = time.time()
            res = capture.question_grads(model, params, ids, prefix)
            for loss in contracts.LOSSES:
                grads[loss][index] = res["grads"][loss]
            entry = dict(row)
            entry.update(enc)
            entry.update({"index": index, "prompt_tokens": len(ids), "prefix_tokens": res["prefix_tokens"],
                          "valid_prefix_tokens": res["valid_prefix_tokens"], "input_ce": res["input_ce"],
                          "prefix_ce": res["prefix_ce"], "input_nll_std": res["input_nll_std"],
                          "input_nll_max": res["input_nll_max"], "prefix_nll_std": res["prefix_nll_std"],
                          "prefix_nll_max": res["prefix_nll_max"],
                          "seconds_generate": t1 - t0, "seconds_backward": time.time() - t1})
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if index == 0:
                g_a = res["grads"]["input"][mask_a]
                if state == "source" and np.abs(g_a).max() != 0.0:
                    raise ValueError("A-block gradient must vanish at the source state")
                if state == "milestone" and not np.abs(g_a).max() > 0.0:
                    raise ValueError("A-block gradient is zero at the adapted state")
            if index % 50 == 0 or index == total - 1:
                spent = time.time() - started
                print("[collect:%s] %d/%d %.1f s/q eta %.1f min" % (
                    state, index + 1, total, spent / (index + 1),
                    spent / (index + 1) * (total - index - 1) / 60.0), flush=True)
    for loss in contracts.LOSSES:
        grads[loss].flush()
    report = {
        "state": state, "questions": total, "dim": dim, "layout": layout,
        "seconds": time.time() - started,
        "peak_memory_mib": round(__import__("torch").cuda.max_memory_allocated() / 2 ** 20, 1),
        "files": {loss: {"path": os.path.join(out, "grads_%s.npy" % loss),
                         "bytes": os.path.getsize(os.path.join(out, "grads_%s.npy" % loss))}
                  for loss in contracts.LOSSES},
        "plan_meta": meta,
    }
    write_json(os.path.join(out, "manifest.json"), report)
    print("[collect:%s] done in %.1f min" % (state, (time.time() - started) / 60.0))
    return 0


def stage_collect64(out):
    capture.setup()
    tokenizer = capture.load_tokenizer()
    model = capture.attach_lora(capture.load_model())
    capture.load_milestone(model)
    layout = capture.layout_of(model)
    params = [p for _, p in capture.trainable(model)]
    records = contracts.load_records()
    recorded = {row["source_index"]: row for row in
                contracts.load_json(contracts.INPUT_TOKENS, contracts.INPUT_TOKENS_SHA)["records"]}
    block = contracts.BATCH64_BLOCK
    order = sorted(records)
    batches = len(order) // block
    os.makedirs(out, exist_ok=True)
    grads = memmap(os.path.join(out, "grads_input_b64.npy"), batches, layout["total"])
    write_json(os.path.join(out, "layout.json"), layout)
    started, cursor = time.time(), 0
    with open(os.path.join(out, "batch_records.jsonl"), "w", encoding="utf-8") as handle:
        for index in range(batches):
            members = order[index * block:(index + 1) * block]
            acc = np.zeros(layout["total"], dtype=np.float64)
            ces = []
            for source_index in members:
                ids, _ = contracts.encode_verified(records[source_index], recorded[source_index], tokenizer)
                res = capture.question_grads(model, params, ids, [], want=("input",))
                acc += res["grads"]["input"].astype(np.float64)
                ces.append(res["input_ce"])
            grads[index] = (acc / block).astype(np.float32)
            handle.write(json.dumps({"batch": index, "source_index": members, "input_ce": ces}) + "\n")
            cursor += block
            if index % 10 == 0 or index == batches - 1:
                spent = time.time() - started
                print("[collect64] %d/%d batches, %.1f s/q, eta %.1f min" % (
                    index + 1, batches, spent / cursor, spent / cursor * (len(order) - cursor) / 60.0),
                    flush=True)
    grads.flush()
    write_json(os.path.join(out, "manifest.json"), {
        "state": "milestone", "batches": batches, "block": block, "dim": layout["total"],
        "questions_used": batches * block, "loss": "input", "seconds": time.time() - started,
        "peak_memory_mib": round(__import__("torch").cuda.max_memory_allocated() / 2 ** 20, 1),
    })
    print("[collect64] done in %.1f min" % ((time.time() - started) / 60.0))
    return 0


def stage_analyze(out, source, milestone, batch64):
    import report
    return report.run(out, source, milestone, batch64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "smoke", "collect", "collect64", "analyze"])
    parser.add_argument("--state", choices=["source", "milestone"], default="source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", default=None)
    parser.add_argument("--milestone", default=None)
    parser.add_argument("--batch64", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--train", default=None)
    parser.add_argument("--contract", default=None)
    parser.add_argument("--ids", default=None)
    args = parser.parse_args()
    for given, expected in ((args.model, contracts.MODEL), (args.train, contracts.DATASET),
                            (args.contract, contracts.CONTRACT), (args.ids, contracts.IDS)):
        if given is not None and given != expected:
            raise SystemExit("unexpected frozen path: %s" % given)
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "plan":
        return stage_plan(args.out)
    if args.stage == "smoke":
        return stage_smoke(args.out)
    if args.stage == "collect":
        return stage_collect(args.out, args.state)
    if args.stage == "collect64":
        return stage_collect64(args.out)
    return stage_analyze(args.out, args.source, args.milestone, args.batch64)


if __name__ == "__main__":
    raise SystemExit(main())
