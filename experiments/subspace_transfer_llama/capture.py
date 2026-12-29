"""数值内核：LoRA 状态装载、贪心前缀生成、逐题双损失梯度。

两个损失都按题内合法位置求均值，梯度对全部 LoRA 参数（A 与 B）取。
"""
import numpy as np
import torch
import torch.nn.functional as F

import contracts

DEVICE = "cuda:0"


def setup(seed=42):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_tokenizer(model_dir=contracts.MODEL):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_dir=contracts.MODEL):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, trust_remote_code=False, attn_implementation="sdpa")
    model = model.to(DEVICE)
    model.config.use_cache = False
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def attach_lora(model, seed=42):
    """Kaiming 初始化 A、B=0（与冻结 TLM 基线 --lora-initialization kaiming 一致）。"""
    from peft import LoraConfig, TaskType, get_peft_model
    torch.manual_seed(seed)
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                     target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                     bias="none", init_lora_weights=True, inference_mode=False)
    model = get_peft_model(model, cfg)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if len(trainable) != contracts.EXPECTED_TRAINABLE or any("lora_" not in n for n, _ in trainable):
        raise ValueError("unexpected trainable set: %d tensors" % len(trainable))
    for _, prm in trainable:
        prm.data = prm.data.to(torch.float32)
    model.eval()
    return model


def load_milestone(model, path=contracts.MILESTONE, sha=contracts.MILESTONE_SHA):
    """把冻结基线的适配器权重装进当前 LoRA 模型，要求张量一一对上。"""
    from safetensors.torch import load_file
    contracts.require_sha(path, sha)
    saved = load_file(path)
    used = set()
    for name, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        key = name.replace(".default.", ".")
        if key not in saved:
            raise ValueError("milestone lacks %s" % key)
        if tuple(saved[key].shape) != tuple(prm.shape):
            raise ValueError("shape mismatch at %s" % key)
        prm.data.copy_(saved[key].to(prm.dtype))
        used.add(key)
    if len(used) != len(saved):
        raise ValueError("unused milestone tensors: %d" % (len(saved) - len(used)))
    model.eval()
    return len(used)


def layout_of(model):
    blocks, offset, counts = [], 0, {"A": 0, "B": 0}
    for name, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        kind = "A" if "lora_A" in name else "B"
        blocks.append({"name": name, "kind": kind, "shape": list(prm.shape),
                       "numel": prm.numel(), "offset": offset,
                       "offset_in_block": counts[kind]})
        offset += prm.numel()
        counts[kind] += prm.numel()
    return {"blocks": blocks, "total": offset, "sizes": counts}


def trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def prefix_mask(prefix_ids):
    """合法位置：第一个 stop/pad 之前的自生成 token（与 Tent 掩码同口径）。"""
    mask = []
    for tok in prefix_ids:
        if tok in contracts.STOP_IDS or tok == contracts.PAD_ID:
            break
        mask.append(True)
    return mask + [False] * (len(prefix_ids) - len(mask))


@torch.no_grad()
def generate_prefix(model, prompt_ids, max_new=contracts.PREFIX_TOKENS):
    from transformers import GenerationConfig
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, num_beams=1,
                           repetition_penalty=1.0, eos_token_id=list(contracts.STOP_IDS),
                           pad_token_id=contracts.PAD_ID)
    seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
    return seq[0, len(prompt_ids):].tolist()


def _flat(grads):
    return torch.cat([g.detach().reshape(-1).to(torch.float32) for g in grads]).cpu().numpy()


def _fill(grads, params):
    return [torch.zeros_like(p) if g is None else g for g, p in zip(grads, params)]


def question_grads(model, params, prompt_ids, prefix_ids, want=("input", "prefix")):
    """单题前向（prompt+前缀），分别对输入 CE 与前缀 CE 求梯度。"""
    L, M = len(prompt_ids), len(prefix_ids)
    ids = torch.tensor([prompt_ids + prefix_ids], dtype=torch.long, device=DEVICE)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    logits = out.logits
    nll_in = F.cross_entropy(logits[0, :L - 1].float(), ids[0, 1:L], reduction="none")
    input_ce = nll_in.mean()

    mask = prefix_mask(prefix_ids)
    targets = [t for t, k in zip(prefix_ids, mask) if k]
    nll_pre = None
    if targets:
        pos = torch.arange(L - 1, L - 1 + M, device=DEVICE)[torch.tensor(mask, device=DEVICE)]
        nll_pre = F.cross_entropy(logits[0][pos].float(),
                                  torch.tensor(targets, dtype=torch.long, device=DEVICE), reduction="none")
        prefix_ce = nll_pre.mean()
    else:
        prefix_ce = None
    del out, logits

    result = {"input_ce": float(input_ce), "prefix_ce": None if prefix_ce is None else float(prefix_ce),
              "prefix_tokens": M, "valid_prefix_tokens": len(targets),
              "input_nll_std": float(nll_in.std(unbiased=False)), "input_nll_max": float(nll_in.max()),
              "prefix_nll_std": None if nll_pre is None else float(nll_pre.std(unbiased=False)),
              "prefix_nll_max": None if nll_pre is None else float(nll_pre.max())}
    order = [name for name in want if name != "prefix" or prefix_ce is not None]
    grads = {}
    for name in order:
        loss = input_ce if name == "input" else prefix_ce
        last = name == order[-1]
        g = torch.autograd.grad(loss, params, retain_graph=not last, allow_unused=True)
        grads[name] = _flat(_fill(g, params))
    if prefix_ce is None and "prefix" in want:
        grads["prefix"] = np.zeros(len(grads["input"]), dtype=np.float32)
    result["grads"] = grads
    return result
