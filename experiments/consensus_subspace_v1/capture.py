"""Single-example input-PPL gradients on LoRA B. No optimizer, generation or scaling."""

import hashlib
import json
import math
import os
import subprocess
import time

import numpy as np
import torch

from contracts import canonical, inputs, read, save, sha, snapshot

DIM = 663552
LAYERS = 36
WIDTH = {"q": 2048, "v": 256}
RANK = 8


def setup(base):
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    base.requires_grad_(False)
    base.config.use_cache = False
    base.gradient_checkpointing_disable()
    set_seed(42)
    model = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=16, lora_dropout=0.0, bias="none",
                                            init_lora_weights=True,
                                            target_modules=["q_proj", "v_proj"],
                                            task_type="CAUSAL_LM"))
    for name, p in model.named_parameters():
        if ".lora_" in name:
            p.data = p.data.float()
        p.requires_grad_(".lora_B." in name)
    return model.eval()


def parameters(model):
    expected = {}
    for i in range(LAYERS):
        for proj, width in WIDTH.items():
            path = f"base_model.model.model.layers.{i}.self_attn.{proj}_proj.lora_"
            expected[path + "A.default.weight"] = (RANK, 2048)
            expected[path + "B.default.weight"] = (width, RANK)
    params, layout, offset = {}, [], 0
    for name, p in model.named_parameters():
        if p.requires_grad != (name in expected and ".lora_B." in name):
            raise ValueError("Unexpected trainable " + name)
        if name not in expected:
            if ".lora_" in name or p.dtype != torch.float16:
                raise ValueError("Unexpected base " + name)
            continue
        if p.shape != expected.pop(name) or p.dtype != torch.float32 or not torch.isfinite(p).all():
            raise ValueError("Adapter shape or precision " + name)
        if bool(torch.count_nonzero(p)) == p.requires_grad:
            raise ValueError("Adapter initialization " + name)
        if p.requires_grad:
            params[name] = p
        layout.append(dict(name=name, shape=list(p.shape), dtype=str(p.dtype),
                           offset=offset if p.requires_grad else None))
        if p.requires_grad:
            offset += p.numel()
    if expected or offset != DIM:
        raise ValueError("Missing adapter " + str(list(expected)[:1]))
    return params, layout


def fingerprints(model):
    groups = {name: hashlib.sha256() for name in ("base", "A", "B")}
    for name, p in model.named_parameters():
        group = "A" if ".lora_A." in name else "B" if ".lora_B." in name else "base"
        h = groups[group]
        h.update(str((name, p.shape, p.dtype)).encode())
        h.update(memoryview(p.detach().cpu().contiguous().numpy()).cast("B"))
    return {k: v.hexdigest() for k, v in groups.items()}


def shifted(logits, ids, manual):
    z = logits[0, :-1].float()
    y = ids[0, 1:]
    if not len(y) or len(z) != len(y):
        raise ValueError("Wrong CE target count")
    nll = torch.logsumexp(z, 1) - z.gather(1, y[:, None]).flatten()
    loss = nll.mean()
    error = None
    if manual:
        ref = nll.detach().double().mean()
        error = abs(float(ref) - loss.item())
        if not error <= 1e-5:
            raise ArithmeticError(f"Manual CE discrepancy {error}")
    stats = dict(nll_std=float(nll.detach().std(unbiased=False)),
                 nll_max=float(nll.detach().max()),
                 nll_min=float(nll.detach().min()))
    return loss, error, stats


def flatten(params, scale, factor):
    parts = []
    for name, p in params.items():
        if p.grad is None:
            raise ValueError("Missing gradient " + name)
        part = p.grad.detach().double() / scale * factor
        if not torch.isfinite(part).all() or not torch.count_nonzero(part):
            raise ArithmeticError("Nonfinite or all-zero block " + name)
        parts.append(part.reshape(-1).float().cpu().numpy())
    return np.concatenate(parts, 0)


def backward(model, params, ids, scale, manual, mode):
    """mode 'ce': backward on CE*scale then rescale by PPL; mode 'ppl': backward on PPL*scale."""
    if mode not in ("ce", "ppl"):
        raise ValueError("Unknown backward mode")
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        with torch.autocast("cuda", dtype=torch.float16, enabled=ids.is_cuda):
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        loss, error, nll_stats = shifted(output.logits, ids, manual)
        ce = loss.item()
        if not math.isfinite(ce) or ce < 0:
            raise ArithmeticError("Nonfinite or negative CE")
        ppl = math.exp(ce)
        if not math.isfinite(ppl):
            raise ArithmeticError("Nonfinite PPL")
        objective = loss if mode == "ce" else loss.exp()
    objective = objective * scale
    objective.backward()
    factor = float(ppl) if mode == "ce" else 1.0
    grad = flatten(params, scale, factor)
    meta = dict(mode=mode, scale=scale, ce=ce, ppl=ppl, factor=factor, manual_error=error, **nll_stats)
    return grad, meta


def compare(ref, g, params):
    a, b = ref.astype(float), g.astype(float)
    n, m = np.linalg.norm(a), np.linalg.norm(b)
    if not (n > 0 and m > 0 and np.isfinite(n + m)):
        raise ValueError("Invalid norm")
    stats = dict(cosine=float((a @ b) / (n * m)), relative_l2=float(np.linalg.norm(a - b) / n),
                 norm_ratio=float(m / n), max_abs=float(abs(a - b).max()), blocks={})
    start = 0
    for name, p in params.items():
        stop = start + p.numel()
        u, v = a[start:stop], b[start:stop]
        if not v.any() or not u.any():
            raise ValueError("Zero block " + name)
        stats["blocks"][name] = dict(min_nonzero=float(abs(v[v != 0]).min()),
                                     zero_rate=float((v == 0).mean()),
                                     zero_flips=int(((u == 0) != (v == 0)).sum()),
                                     norm_ratio=float(np.linalg.norm(v) / np.linalg.norm(u)),
                                     max_abs=float(abs(u - v).max()))
        start = stop
    if start != len(a):
        raise ValueError("Parameter layout mismatch")
    return stats


def checks(stage, j):
    """Planned backward count: smoke32 = 32 + 2 repeats + 2 direct-PPL controls = 36."""
    if stage == "smoke32":
        plan = [("ce", 1024)]
        if j < 2:
            plan += [("ppl", 128), ("ce", 1024)]
        return plan
    return [("ce", 1024)]


def gate(record, j):
    if record["mode"] not in ("ce", "ppl") or not math.isfinite(record["relative_l2"] + record["cosine"]):
        raise ArithmeticError("Invalid mode or diagnostic")
    if record["mode"] == "ppl":
        if record["cosine"] < 0.9999 or record["relative_l2"] > 0.05:
            raise ArithmeticError("Direct-PPL control mismatch")
    elif record["position"] > 0:
        if record["relative_l2"] > 0.001:
            raise ArithmeticError("Repeat mismatch")


def text_features(tokenizer, ids):
    texts = [tokenizer.decode([i]) for i in ids]
    n = len(texts)
    digits = sum(any(ch.isdigit() for ch in t) for t in texts) / n
    punct = sum(bool(t.strip()) and all(not ch.isalnum() and not ch.isspace() for ch in t.strip())
                for t in texts) / n
    upper = sum(any(ch.isupper() for ch in t) for t in texts) / n
    unique = len(set(ids)) / n
    grams = [tuple(ids[i:i + 3]) for i in range(max(0, n - 2))]
    repeat3 = 1.0 - (len(set(grams)) / len(grams)) if grams else 0.0
    return dict(digits=digits, punct=punct, upper=upper, unique=unique, repeat3=repeat3)


def sample(model, params, ids, j, stage, log, out, keep):
    first = None
    ref = None
    for position, (mode, scale) in enumerate(checks(stage, j)):
        tick = time.monotonic()
        try:
            g, meta = backward(model, params, ids, scale, j == position == 0, mode)
        except Exception as exc:
            log(dict(position=position, mode=mode, scale=scale, error=str(exc),
                     seconds=time.monotonic() - tick))
            raise
        meta.update(position=position)
        if keep:
            path = out / f"row-{j:03d}-{position}.npy"
            with path.open("xb") as f:
                np.save(f, g, allow_pickle=False)
            meta.update(file=path.name, sha256=sha(path))
        if position == 0:
            ref, first = g, meta.copy()
        record = dict(**meta, **compare(ref, g, params), seconds=time.monotonic() - tick)
        log(record)
        gate(record, j)
    return ref, first


def collect(args, order, progress, stats):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or torch.cuda.is_initialized():
        raise RuntimeError("Workspace must be configured before CUDA")
    torch.use_deterministic_algorithms(True)
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("Strict determinism required")
    stats.update(deterministic=True, workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    import peft
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    versions = dict(transformers=transformers.__version__, peft=peft.__version__,
                    torch=str(torch.__version__), numpy=np.__version__)
    contract = read(args.contract)
    snapshot(args.model, contract, versions)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                        trust_remote_code=False, use_fast=True)
    if type(tok).__name__ != "Qwen2TokenizerFast":
        raise ValueError("Tokenizer")
    rows = inputs(args.train, tok, order)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("One leased GPU required")
    if "2080 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("Wrong GPU")
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).splitlines()[0]
    stats.update(versions=versions, device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                 driver=driver, physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                 threads=torch.get_num_threads(), autocast="float16", sdpa=True, tf32=False,
                 fp16_reduced_precision_reduction=True, checkpointing=False, cache=False)
    progress("loading")
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, use_safetensors=True,
                                                trust_remote_code=False, torch_dtype=torch.float16,
                                                attn_implementation="sdpa").to("cuda")
    model = setup(base)
    stats["attention_implementation"] = base.config._attn_implementation
    if stats["attention_implementation"] != "sdpa":
        raise ValueError("Unexpected attention implementation")
    params, layout = parameters(model)
    initial = fingerprints(model)
    save(args.out / "parameters.json", dict(layout=layout, layout_sha=canonical(layout), initial=initial))
    block_names = [item["name"] for item in layout if item["offset"] is not None]
    offsets = [item["offset"] for item in layout if item["offset"] is not None]
    sizes = [int(np.prod(item["shape"])) for item in layout if item["offset"] is not None]
    norms = np.zeros((len(rows), len(offsets)), dtype=np.float64)
    x = np.lib.format.open_memmap(args.out / "gradients.npy", mode="w+", dtype="float32",
                                  shape=(len(rows), DIM))
    with (args.out / "samples.jsonl").open("x") as samples, (args.out / "checks.jsonl").open("x") as log:
        for j, (tokens, meta) in enumerate(rows):
            i = meta["source_index"]
            progress("collecting", i)
            def record(r):
                print(json.dumps(dict(source_index=i, **r), allow_nan=False), file=log, flush=True)
            tick = time.monotonic()
            g, first = sample(model, params, torch.tensor([tokens], device="cuda"), j,
                              args.stage, record, args.out, args.stage == "smoke32")
            x[j] = g
            x.flush()
            for b, (off, size) in enumerate(zip(offsets, sizes)):
                norms[j, b] = float(np.linalg.norm(g[off:off + size].astype(np.float64)))
            feats = text_features(tok, tokens)
            print(json.dumps(dict(row=j, **meta, **first, **feats,
                                  norm=float(np.linalg.norm(g.astype(np.float64))),
                                  seconds=time.monotonic() - tick), allow_nan=False),
                  file=samples, flush=True)
    np.save(args.out / "block_norms.npy", norms, allow_pickle=False)
    save(args.out / "block_layout.json", dict(names=block_names, offsets=offsets, sizes=sizes))
    progress("verifying")
    final = fingerprints(model)
    save(args.out / "final.json", final)
    if initial != final:
        raise ValueError("Model parameters changed")
