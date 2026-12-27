"""Prompt builders for G1 (generic rewrite) and G2 (evaluator-guided rewrite).

Fair comparison: G1 and G2 share the SAME system message and base rules.
The only difference is that G2 also receives the evaluator's weak/strong dimensions.
"""
import json
import random
import re
from pathlib import Path

from src.generation.common import DIMS

_TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "configs" / "generation" / "prompt_templates.json"


def load_templates(path=_TEMPLATE_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def last_student_turn(history):
    turns = re.findall(r"Student:\s*(.*?)(?=\n\s*Tutor:|$)", history, flags=re.S)
    return re.sub(r"\s+", " ", turns[-1]).strip() if turns else ""


def pick_examples(train_rows, k, seed):
    """Style examples = real replies from TRAIN rated Yes on all 4 dimensions (never val/test).

    Improvement over v4: prefer examples from distinct dialogues and distinct student turns, so the
    few-shot block does not accidentally show two answers to the same problem (or the same phrasing).
    """
    pool = sorted((r for r in train_rows
                   if all(r["labels"].get(d) == 2 for d in DIMS)
                   and 8 <= len(r["reply"].split()) <= 40 and "###" not in r["reply"]
                   and 0 < len(last_student_turn(r["history"]).split()) <= 25),
                  key=lambda r: r["id"])
    random.Random(seed).shuffle(pool)
    picked, dialogues, students = [], set(), set()
    for r in pool:
        if len(picked) >= k:
            break
        student = last_student_turn(r["history"])
        did = r.get("conversation_id")
        if (did is not None and did in dialogues) or student.lower() in students:
            continue
        picked.append(r)
        if did is not None:
            dialogues.add(did)
        students.add(student.lower())
    for r in pool:  # only if the distinct pool is smaller than k
        if len(picked) >= k:
            break
        if r not in picked:
            picked.append(r)
    return [{"student": last_student_turn(r["history"]), "reply": re.sub(r"\s+", " ", r["reply"]).strip()}
            for r in picked[:k]]


def _examples_block(examples, tpl):
    if not examples:
        return None
    lines = [tpl["examples_header"]]
    for i, e in enumerate(examples, 1):
        lines.append(f'{i}) Student said: "{e["student"]}"\n   Tutor replied: "{e["reply"]}"')
    return "\n".join(lines)


def _body(history, reply, task, extra, rules, examples_block=None):
    parts = []
    if examples_block:
        parts.append(examples_block)
    parts += [f"Dialogue so far:\n{history}", f"Original tutor reply:\n{reply}", task]
    if extra:
        parts.append(extra)
    parts.append("Rules:\n" + "\n".join(f"- {r}" for r in rules))
    parts.append("Improved tutor reply:")
    return "\n\n".join(parts)


def build_g1(history, reply, tpl, examples=None):
    user = _body(history, reply, tpl["G1"]["task"], None, tpl["base_rules"], _examples_block(examples, tpl))
    return [{"role": "system", "content": tpl["system"]}, {"role": "user", "content": user}]


def build_g2(history, reply, ratings, tpl, examples=None):
    """ratings: dict dim -> 0/1/2/None (None = unknown, treated as neither weak nor strong)."""
    g2 = tpl["G2"]
    weak = [d for d in DIMS if ratings.get(d) is not None and ratings[d] < 2]
    strong = [d for d in DIMS if ratings.get(d) == 2]
    lines = []
    if weak:
        lines.append("Weaknesses to fix:\n" + "\n".join(f"- {g2['fix'][d]}" for d in weak))
    if strong:
        lines.append("While fixing them, " + "; ".join(g2["keep"][d] for d in strong) + ".")
    user = _body(history, reply, g2["task"], "\n".join(lines), tpl["base_rules"], _examples_block(examples, tpl))
    return [{"role": "system", "content": tpl["system"]}, {"role": "user", "content": user}]


def retry_instructions(rejections):
    """Turn round-1 rejection codes into concrete instructions for the adaptive second round."""
    out = []
    for code in rejections or []:
        c = str(code)
        if "ungrounded_numbers" in c:
            nums = c.split("ungrounded_numbers:", 1)[-1].replace(",", ", ")
            out.append(f"Do not use any number that is not already in the dialogue ({nums}).")
        elif "ungrounded_units" in c:
            out.append(f"Do not use a unit that is not already in the dialogue ({c.split('ungrounded_units:', 1)[-1]}).")
        elif "arithmetic_error" in c:
            out.append("Do not write an incorrect arithmetic statement; do not calculate a new value.")
        elif "possible_answer_leak" in c or "answer_value_leak" in c:
            out.append("Do not reveal the final answer or the corrected value in any form.")
        elif "restates_corrected_values" in c:
            out.append("Do not repeat the corrected operands or expression; point to the step instead.")
        elif "third_person" in c:
            out.append("Speak directly to the student as 'you', never 'the student'.")
        elif c == "empty" or "truncated" in c:
            out.append("Write complete sentences and stop before the token limit.")
        elif "too_long" in c:
            out.append("Keep it to 1-3 short sentences, under 45 words.")
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x); uniq.append(x)
    return uniq


def build_g2_retry(history, reply, ratings, tpl, examples=None, rejections=None):
    """G2 + explicit 'avoid these mistakes' block, used only when round 1 produced no eligible candidate."""
    msgs = build_g2(history, reply, ratings, tpl, examples)
    fixes = retry_instructions(rejections)
    if fixes:
        msgs[1]["content"] += "\n\nYour previous drafts were rejected. Fix these specific problems:\n" + \
            "\n".join(f"- {f}" for f in fixes) + "\nImproved tutor reply:"
    return msgs
