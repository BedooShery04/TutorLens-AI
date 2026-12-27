"""Shared helpers for Member 6 (Generative AI & Feedback Improvement).

Rules enforced here (from the team guide):
  * only train/val are ever loaded -> the closed test set is never touched
  * tutor_id is analysis-only and is NEVER put in a prompt
  * dimension order is fixed: identification, location, guidance, actionability
"""
import json
import re
import random
from pathlib import Path

DIMS = ["identification", "location", "guidance", "actionability"]
ALLOWED_SPLITS = {"train", "val"}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_split(data_dir, split):
    """Load train.jsonl or val.jsonl. Refuses anything else (e.g. test)."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Split '{split}' is not allowed for Member 6 (train/val only).")
    path = Path(data_dir) / f"{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert all(r["split"] == split for r in rows), "split field mismatch"
    return rows


def weak_dims(labels):
    """Dimensions rated No (0) or To some extent (1). Missing (None) is ignored."""
    return [d for d in DIMS if labels.get(d) is not None and labels[d] < 2]


def norm_history(h):
    return re.sub(r"\W+", " ", (h or "").lower()).strip()


def pick_dev_subset(rows, n, seed, exclude_histories=None):
    """Deterministic subset of rows that have at least one weak dimension.
    exclude_histories: optional set of normalised histories (see norm_history), e.g. all TRAIN histories, so that a
    dev dialogue that also occurs in train is never used (data-leakage control)."""
    candidates = sorted((r for r in rows if weak_dims(r["labels"])
                         and not (exclude_histories and norm_history(r["history"]) in exclude_histories)), key=lambda r: r["id"])
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:n]


def build_messages(history, reply):
    """Basic prompt for the smoke test only. Real G1/G2 templates come in step 3."""
    system = (
        "You are an expert math tutor. Rewrite the tutor's last reply so it helps the "
        "student discover and fix their own mistake. Do not reveal the final answer. "
        "Output only the improved tutor reply."
    )
    user = (
        f"Dialogue so far:\n{history}\n\n"
        f"Original tutor reply:\n{reply}\n\n"
        "Improved tutor reply:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def load_model(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, cfg["dtype"]) if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg["model_revision"])
    kw = dict(revision=cfg["model_revision"], device_map="auto")
    try:  # transformers >= 4.56 uses `dtype`; older versions (e.g. 4.48) only know `torch_dtype`
        model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=dtype, **kw)
    model.eval()
    return tok, model


def generate(tok, model, messages, cfg, seed, num_return_sequences=1):
    import torch
    from transformers import set_seed

    set_seed(seed)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=cfg["max_new_tokens"],
            do_sample=cfg["do_sample"],
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            num_return_sequences=num_return_sequences,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[:, inputs["input_ids"].shape[1]:]  # decode only the new part
    return [tok.decode(t, skip_special_tokens=True).strip() for t in new_tokens], int(inputs["input_ids"].shape[1])
