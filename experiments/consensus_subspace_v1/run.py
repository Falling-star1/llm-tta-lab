"""Entry point for consensus_subspace_v1: smoke32 (GPU), collect (GPU), analyze (CPU)."""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from contracts import STAGES, canonical, read, save, selected, sha  # noqa: E402

SOURCES = ("PROTOCOL.md", "README.md", "run.py", "capture.py", "contracts.py", "geometry.py",
           "attribution.py", "features.py", "estimators.py", "report.py")
COLLECT_INPUTS = {"settings.json", "gradients.npy", "samples.jsonl", "checks.jsonl",
                  "parameters.json", "final.json", "block_norms.npy", "block_layout.json"}


def clean(value):
    """Make metrics JSON-safe: non-finite floats become null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


def prepare(out):
    if out.is_symlink():
        raise FileExistsError("Linked output")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty output")
    (out / "started").touch(exist_ok=False)


def manifest(root, names):
    result = {}
    for name in sorted(names):
        p = root / name
        if p.is_symlink() or not p.is_file() or not p.stat().st_size:
            raise ValueError("Missing artifact " + name)
        result[name] = sha(p)
    return result


def request(args, protocol):
    eid = os.environ.get("LAB_EXPERIMENT_ID")
    if not eid or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("Offline labctl lease required")
    r = read(args.out.parent / "request.json")
    if (r["experiment_id"] != eid or r["protocol_id"] != protocol or r["seed"] != 42
            or r["code_files"] != manifest(Path(__file__).parent, SOURCES)
            or r["gpu_count"] != 1 or r["legacy_lock_policy"] != "wrapper"):
        raise ValueError("Stage or lease mismatch")
    for key, p in [("dataset", args.train), ("model_contract", args.contract), ("sample_ids", args.ids)]:
        if r["inputs"][key] != {"path": str(p), "sha256": sha(p)}:
            raise ValueError("Wrong bound input " + key)
    return eid


def verify_smoke(out, order):
    records = []
    with (out / "checks.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if "file" in r:
                if sha(out / r["file"]) != r["sha256"]:
                    raise ValueError("Gradient file hash")
            if not (0.0 <= r["relative_l2"] <= (0.05 if r["mode"] == "ppl" else 0.001)):
                raise ValueError("Invalid gradient check")
            if r["mode"] == "ppl" and not r["cosine"] >= 0.9999:
                raise ValueError("Invalid direct-PPL control")
            records.append((r["source_index"], r["mode"], r["scale"]))
    expected = []
    for i, key in enumerate(order):
        expected.append((key, "ce", 1024))
        if i < 2:
            expected.append((key, "ppl", 128))
            expected.append((key, "ce", 1024))
    if records != expected:
        raise ValueError("Missing diagnostic records")
    return len(records)


def verify_collect(out, order):
    samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    if [s["source_index"] for s in samples] != list(order):
        raise ValueError("Sample order")
    for s in samples:
        if s["mode"] != "ce" or s["scale"] != 1024 or s["tokens"] - 1 != s["targets"]:
            raise ValueError("Unexpected sample configuration")
        if not (s["norm"] > 0 and s["ppl"] > 0):
            raise ValueError("Invalid sample norm or PPL")
    if read(out / "parameters.json")["initial"] != read(out / "final.json"):
        raise ValueError("Parameter fingerprint mismatch")
    return len(samples)


def execute(args):
    out = args.out
    prepare(out)
    start = time.monotonic()
    events = []
    stats = {}
    result = dict(execution_status="FAILED", quality_status="FAIL")

    def progress(stage, i=None):
        events.append(dict(stage=stage, source_index=i, seconds=time.monotonic() - start))
        save(out / f"event-{len(events):03d}.json", events[-1])

    try:
        progress("preflight")
        order, derived, roles = selected(args.stage, args.ids)
        protocol = STAGES[args.stage]["protocol"]
        eid = request(args, protocol)
        save(out / "settings.json", dict(
            stage=args.stage, protocol=protocol, experiment_id=eid, seed=42,
            order=order, order_sha=canonical(order), roles=roles,
            derived=derived, derived_sha=canonical(derived),
            plan_sha=sha(args.ids), dataset_sha=sha(args.train),
            contract_sha=sha(args.contract), model_contract=read(args.contract),
            configuration=dict(lora_r=8, alpha=16, dropout=0, init="kaiming",
                               fp16_base=True, adapter="float32", scale=1024,
                               ppl_control=128 if args.stage == "smoke32" else None,
                               loss="input PPL = exp(shifted mean CE)",
                               backward="CE*1024 then FP64 rescale by PPL",
                               gradient="LoRA B", targets=["q_proj", "v_proj"],
                               deterministic=True, workspace=":4096:8"),
            code=manifest(Path(__file__).parent, SOURCES), argv=sys.argv))
        import capture
        capture.collect(args, order, progress, stats)
        gc.collect()
        capture.torch.cuda.empty_cache()
        progress("verifying")
        count = verify_smoke(out, order) if args.stage == "smoke32" else verify_collect(out, order)
        names = set(COLLECT_INPUTS)
        if args.stage == "smoke32":
            names |= {f"row-{j:03d}-{p}.npy" for j in range(len(order)) for p in range(1 if j > 1 else 3)}
        files = manifest(out, names)
        save(out / "artifacts.json", files)
        progress("complete")
        result.update(execution_status="SUCCEEDED", quality_status="PASS", stage=args.stage,
                      count=count, manifest_sha=sha(out / "artifacts.json"),
                      analysis_code=manifest(Path(__file__).parent, SOURCES))
    except BaseException as exc:
        result.update(error=f"{type(exc).__name__}: {exc}", last_event=events[-1] if events else None)
        raise
    finally:
        if "capture" in sys.modules:
            cuda = sys.modules["capture"].torch.cuda
            if cuda.is_initialized():
                stats.update(peak_allocated=cuda.max_memory_allocated(),
                             peak_reserved=cuda.max_memory_reserved())
        stats["elapsed_seconds"] = time.monotonic() - start
        save(out / "metrics.json", clean(dict(**result, resources=stats)))


def execute_analyze(args):
    from report import analyze

    out = args.out
    if out.is_symlink():
        raise FileExistsError("Linked output")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Nonempty output")
    started = time.monotonic()
    result = dict(execution_status="FAILED", quality_status="FAIL", stage="analyze")
    try:
        R = analyze(args.source, out, figures=args.figures, blocks=not args.skip_blocks,
                    source_cache=args.source_cache)
        result.update(execution_status="SUCCEEDED", quality_status="PASS",
                      verdicts=R["verdicts"], gate=R["gate"],
                      code=manifest(Path(__file__).parent, SOURCES))
    except BaseException as exc:
        result.update(error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["resources"] = dict(elapsed_seconds=time.monotonic() - started)
        save(out / "metrics.json", clean(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("smoke32", "collect"):
        cmd = sub.add_parser(stage, allow_abbrev=False)
        for key in ("model", "train", "contract", "ids", "out"):
            cmd.add_argument("--" + key, type=Path, required=True)
    cmd = sub.add_parser("analyze", allow_abbrev=False)
    cmd.add_argument("--source", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--source-cache", type=Path, default=None)
    cmd.add_argument("--figures", action="store_true")
    cmd.add_argument("--skip-blocks", action="store_true")
    args = parser.parse_args()
    if args.stage == "analyze":
        execute_analyze(args)
    else:
        execute(args)


if __name__ == "__main__":
    main()
