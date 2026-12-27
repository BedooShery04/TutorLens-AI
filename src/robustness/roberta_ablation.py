import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer, set_seed

from src.multi_task.model import TASKS, Evaluator, encode_batch as encode, masked_loss


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_split(data, split):
    path = data / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError(f"Expected rows from split {split} in {path}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate row IDs in {path}")
    return {row["id"]: row for row in rows}


def prepare_pairs(pairs, source, tokenizer, max_length, *, style):
    prepared = {}
    special_tokens = tokenizer.num_special_tokens_to_add(pair=True)
    for pair in pairs:
        key = pair["id"]
        row = source[key]
        if (key in prepared or pair["original"] != row["reply"]
                or not pair["edited"].strip() or pair["edited"] == row["reply"]):
            raise ValueError(f"Invalid or duplicate pair for {key}")
        if style and pair["labels"] != row["labels"]:
            raise ValueError(f"Style grades do not match source for {key}")
        if not style and (
            pair["original_grade"] != row["labels"][pair["task"]]
            or pair["expected_grade"] not in range(3)
            or pair["expected_grade"] == pair["original_grade"]
        ):
            raise ValueError(f"Invalid content intervention for {key}")
        history_tokens = len(tokenizer.encode(row["history"], add_special_tokens=False))
        for reply in (pair["original"], pair["edited"]):
            reply_tokens = len(tokenizer.encode(reply, add_special_tokens=False))
            if history_tokens + reply_tokens + special_tokens > max_length:
                raise ValueError(f"Pair {key} would truncate context or feedback")
        prepared[key] = {**row, "reply": pair["edited"]}
    if not prepared:
        raise ValueError("Expected at least one manually written pair")
    return prepared


def tensors(tokenizer, rows):
    rows = list(rows)
    x, mask = encode(tokenizer, [r["history"] for r in rows], [r["reply"] for r in rows])
    targets = torch.tensor([
        [r["labels"][task] if r["labels"][task] is not None else -100 for task in TASKS]
        for r in rows
    ])
    return x, mask, targets


def make_batches(train_size, pair_slots, batch_size, seed):
    # Keep both views together. The same schedule is reused verbatim for all runs.
    generator = torch.Generator().manual_seed(seed)
    batch = []
    paired = []
    for index in torch.randperm(train_size, generator=generator).tolist():
        slots = [index, pair_slots[index]] if index in pair_slots else [index]
        if len(batch) + len(slots) > batch_size:
            yield batch, paired
            batch, paired = [], []
        if len(slots) == 2:
            paired.append(len(batch))
        batch.extend(slots)
    if batch:
        yield batch, paired


def forward(model, x, mask, device):
    # The original encoder pads on the right to 384. Discard columns masked in
    # every example in this batch before sending it to the GPU.
    width = int(mask.sum(dim=1).max())
    return model(x[:, :width].to(device), mask[:, :width].to(device))


def js_loss(logits, labels, paired):
    left = logits[paired].float().log_softmax(-1)
    right = logits[[index + 1 for index in paired]].float().log_softmax(-1)
    midpoint = torch.logaddexp(left, right) - math.log(2)
    divergence = 0.5 * (
        (left.exp() * (left - midpoint)).sum(-1)
        + (right.exp() * (right - midpoint)).sum(-1)
    )
    return divergence[labels[paired] >= 0].mean()


@torch.inference_mode()
def infer(model, data, batch_size, device):
    model.eval()
    x, mask, _ = data
    logits = torch.cat([
        forward(model, x[i:i + batch_size], mask[i:i + batch_size], device).cpu()
        for i in range(0, len(x), batch_size)
    ])
    if not torch.isfinite(logits).all():
        raise ValueError("Evaluation produced nonfinite logits")
    return logits


def scores(logits, labels):
    predictions = logits.argmax(-1)
    by_task = {}
    for i, task in enumerate(TASKS):
        valid = labels[:, i] >= 0
        gold = labels[valid, i]
        pred = predictions[valid, i]
        by_task[task] = {
            "macro_f1": f1_score(gold, pred, average="macro", labels=[0, 1, 2], zero_division=0),
            "accuracy": accuracy_score(gold, pred),
        }
    return {
        **{metric: sum(task[metric] for task in by_task.values()) / len(TASKS)
           for metric in ("macro_f1", "accuracy")},
        "by_task": by_task,
    }


def save_logits(path, ids, logits, labels, view):
    write_csv(path, [
        dict(id=key, view=view, task=task,
             label=labels[i, j].item() if labels[i, j] >= 0 else None,
             prediction=logits[i, j].argmax().item(),
             **{f"logit_{k}": value for k, value in enumerate(logits[i, j].tolist())})
        for i, key in enumerate(ids) for j, task in enumerate(TASKS)
    ])


def robustness(out, test_ids, test_logits, style, style_logits, content_pairs, content_logits):
    by_id = dict(zip(test_ids, test_logits))
    original_style = torch.stack([by_id[key] for key in style]).argmax(-1)
    edited_style = style_logits.argmax(-1)
    style_changes = original_style != edited_style
    content = []
    grade_values = torch.arange(3)
    for pair, edited in zip(content_pairs, content_logits):
        key, task = pair["id"], pair["task"]
        index = TASKS.index(task)
        original_score = (by_id[key][index].softmax(-1) * grade_values).sum().item()
        edited_score = (edited[index].softmax(-1) * grade_values).sum().item()
        change = edited_score - original_score
        intended = pair["expected_grade"] - pair["original_grade"]
        content.append(dict(id=key, task=task, original_grade=pair["original_grade"],
                            expected_grade=pair["expected_grade"], original_score=original_score,
                            edited_score=edited_score, score_change=change,
                            agrees=change * intended > 0))
    write_csv(out / "content_direction.csv", content)
    return {
        "style_pair_count": len(style),
        "style_flip_rate": style_changes.float().mean().item(),
        "style_flip_rate_by_task": dict(zip(TASKS, style_changes.float().mean(0).tolist())),
        "content_pair_count": len(content),
        "content_sensitivity": sum(row["agrees"] for row in content) / len(content),
    }


def run(args):
    cfg = read_json(args.checkpoint / "config.json")
    settings = read_json(args.config)
    batch_size = settings["batch_size"]
    if batch_size < 2 or settings["js_weight"] <= 0:
        raise ValueError("The batch must hold both views and the JS weight must be positive")
    device_name = torch.cuda.get_device_name()
    if settings["accelerator"] not in device_name or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected a BF16-capable {settings['accelerator']}, got {device_name}")
    device = torch.device("cuda")
    device_properties = {"device": device_name, "torch": torch.__version__}

    train = load_split(args.data, "train")
    val = load_split(args.data, "val")
    # Training never opens the closed test; private evaluation is explicitly opt-in.
    test = None
    if args.private_data is not None:
        if args.private_pairs is None: raise ValueError("--private-pairs required")
        test = load_split(args.private_data, "test")
    for field in ("id", "conversation_id", "history"):
        seen = set()
        for split in (train, val) if test is None else (train, val, test):
            values = {row[field] for row in split.values()}
            if seen & values:
                raise ValueError(f"Split overlap in {field}")
            seen.update(values)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "tokenizer", use_fast=False)
    if tokenizer.padding_side != "right" or tokenizer.model_max_length < cfg["max_length"]:
        raise ValueError("Unexpected source tokenizer length or padding side")
    pairs = read_json(args.pairs)
    train_aug = prepare_pairs(pairs["train"], train, tokenizer, cfg["max_length"], style=True)
    if test is not None:
        heldout_pairs = read_json(args.private_pairs)
        style = prepare_pairs(heldout_pairs["style"], test, tokenizer, cfg["max_length"], style=True)
        content = prepare_pairs(heldout_pairs["content"], test, tokenizer, cfg["max_length"], style=False)
    train_idx = {key: i for i, key in enumerate(train)}
    pair_slots = {train_idx[key]: len(train) + i for i, key in enumerate(train_aug)}
    baseline_data = tensors(tokenizer, [*train.values(), *(train[key] for key in train_aug)])
    augmented_data = tensors(tokenizer, [*train.values(), *train_aug.values()])
    val_data = tensors(tokenizer, val.values())
    schedule = [
        list(make_batches(len(train), pair_slots, batch_size, cfg["seed"] + epoch))
        for epoch in range(cfg["epochs"])
    ]
    total_steps = sum(map(len, schedule))
    checkpoint = args.checkpoint / "weights.safetensors"
    with checkpoint.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "source_config": cfg, "ablation_config": settings, **device_properties,
        "source_checkpoint_sha256": checkpoint_sha, "training_steps": total_steps,
        "examples_per_epoch": len(train) + len(train_aug),
        "train_rows": len(train), "train_pairs": len(train_aug),
        "training_pair_label_counts": {
            task: dict(Counter(row["labels"][task] for row in train_aug.values()))
            for task in TASKS
        },
    })
    encoder_config = AutoConfig.from_pretrained(args.checkpoint / "encoder")
    summary = []
    for name, dataset in [
        ("baseline", baseline_data),
        ("augmentation", augmented_data),
        ("augmentation_js", augmented_data),
    ]:
        out = args.output / name
        out.mkdir()
        set_seed(cfg["seed"])
        model = Evaluator(AutoModel.from_config(encoder_config, add_pooling_layer=False), cfg["dropout"])
        load_model(model, str(checkpoint), strict=True)
        model.encoder.embeddings.requires_grad_(False)
        for layer in model.encoder.encoder.layer[:cfg["freeze"]]:
            layer.requires_grad_(False)
        model.to(device)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=cfg["lr"], weight_decay=settings["weight_decay"],
        )
        x, mask, targets = dataset
        class_weights = None
        if cfg.get("weighted", False):
            counts = torch.stack([
                torch.bincount(col[col >= 0], minlength=3)
                for col in baseline_data[2][:len(train)].T
            ])
            class_weights = (counts.sum(1, keepdim=True) / (3 * counts.clamp_min(1))).to(device)
        best_f1, best_step, step = -1.0, 0, 0
        history = []
        for epoch, batches in enumerate(schedule, 1):
            model.train()
            epoch_losses = []
            for indices, paired in batches:
                optimizer.zero_grad(set_to_none=True)
                y = targets[indices].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = forward(model, x[indices], mask[indices], device)
                    loss = masked_loss(logits.float(), y, class_weights, cfg["task_weights"])
                if loss is None:
                    raise ValueError("Unlabeled training batch")
                if name == "augmentation_js" and paired:
                    loss = loss + settings["js_weight"] * js_loss(logits, y, paired)
                if not torch.isfinite(loss):
                    raise ValueError(f"{name}: nonfinite loss at step {step + 1}")
                loss.backward()
                optimizer.step()
                step += 1
                epoch_losses.append(loss.detach())
            val_logits = infer(model, val_data, batch_size, device)
            metrics = scores(val_logits, val_data[2])
            entry = dict(epoch=epoch, step=step, loss=torch.stack(epoch_losses).mean().item(),
                         val_macro_f1=metrics["macro_f1"], val_accuracy=metrics["accuracy"])
            history.append(entry)
            write_csv(out / "history.csv", history)
            print(name, entry, flush=True)
            if metrics["macro_f1"] > best_f1:
                best_f1, best_step = metrics["macro_f1"], step
                temporary = out / "weights.tmp"
                save_model(model, str(temporary))
                temporary.replace(out / "weights.safetensors")
        if step != total_steps:
            raise RuntimeError(f"{name} completed {step} steps, expected {total_steps}")
        load_model(model, str(out / "weights.safetensors"), strict=True)
        val_logits = infer(model, val_data, batch_size, device)
        val_metrics = scores(val_logits, val_data[2])
        if val_metrics["macro_f1"] != best_f1:
            raise RuntimeError(f"{name} checkpoint does not reproduce its validation score")
        save_logits(out / "val_logits.csv", val, val_logits, val_data[2], "original")
        # Make each export self-contained without altering the trained weights.
        import shutil
        for artifact in ("encoder", "tokenizer", "config.json", "label_map.json"):
            source = args.checkpoint / artifact
            if source.is_dir(): shutil.copytree(source, out / artifact)
            else: shutil.copy2(source, out / artifact)
        record = dict(run=name, steps=step, best_step=best_step, validation=val_metrics)
        item = dict(run=name, steps=step, best_step=best_step, val_macro_f1=best_f1,
                    test_macro_f1=None, test_accuracy=None, style_flip_rate=None, content_sensitivity=None)
        if test is not None:
            test_data = tensors(tokenizer, test.values())
            style_data = tensors(tokenizer, style.values())
            content_data = tensors(tokenizer, content.values())
            test_logits = infer(model, test_data, batch_size, device)
            style_logits = infer(model, style_data, batch_size, device)
            content_logits = infer(model, content_data, batch_size, device)
            save_logits(out / "test_logits.csv", test, test_logits, test_data[2], "original")
            save_logits(out / "style_logits.csv", style, style_logits, style_data[2], "style")
            content_labels = torch.full_like(content_data[2], -100)
            for i, pair in enumerate(heldout_pairs["content"]):
                content_labels[i, TASKS.index(pair["task"])] = pair["expected_grade"]
            save_logits(out / "content_logits.csv", content, content_logits, content_labels, "content")
            test_metrics = scores(test_logits, test_data[2])
            robust = robustness(out, test, test_logits, style, style_logits, heldout_pairs["content"], content_logits)
            record.update(test=test_metrics, robustness=robust)
            item.update(test_macro_f1=test_metrics["macro_f1"], test_accuracy=test_metrics["accuracy"],
                        style_flip_rate=robust["style_flip_rate"], content_sensitivity=robust["content_sensitivity"])
        write_json(out / "metrics.json", record)
        summary.append(item)
        write_csv(args.output / "comparison.csv", summary)
        del optimizer, model
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continue the exported RoBERTa checkpoint")
    for argument in ("data", "checkpoint", "pairs", "config", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--private-data", type=Path)
    parser.add_argument("--private-pairs", type=Path)
    run(parser.parse_args())
