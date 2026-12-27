"""Tests for the part-6 improvements proposed by Member 8 (stdlib only, no GPU deps)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import src.generation.generate as G
from src.generation.postprocess import clean_candidate
from src.generation.prompts import build_g2_retry, load_templates, pick_examples, retry_instructions
from src.generation.rank_candidates import rank_candidates
from src.generation.verify import make_verifier, operand_pairs

DIMS = ["identification", "location", "guidance", "actionability"]
HIST = "Student: I added 24 and 18 and got 40.\nTutor: Check your addition."


class StubEvaluator:
    """Frozen-evaluator stub: maps reply text -> {dim: score in [0, 2]}."""

    def __init__(self, table):
        self.table = table

    def score(self, history, replies):
        return [self.table.get(t, {d: 1.0 for d in DIMS}) for t in replies]

    def classes(self, history, reply):
        return {d: 0 for d in DIMS}


class StubGenerator:
    """Generator stub that returns one scripted round of raw candidates per call."""

    def __init__(self, rounds):
        self.cfg = {"model_name": "stub", "retry_on_reject": False}
        self.rounds = list(rounds)
        self.calls = 0

    def raw_candidates(self, messages, seed):
        return self.rounds[self.calls]

    def candidates(self, history, reply, ratings, mode, seed):
        raw = self.raw_candidates(None, seed)
        return raw, [clean_candidate(x) for x in raw]

    def candidates_retry(self, history, reply, ratings, rejections, seed):
        self.calls += 1
        self.last_rejections = rejections
        raw = self.raw_candidates(None, seed)
        return raw, [clean_candidate(x) for x in raw]


def case(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    assert ok, name


# 1. few-shot examples avoid repeating a dialogue / student turn
rows = [
    {"id": str(i), "conversation_id": c, "history": f"Student: {s}\nTutor: ok",
     "reply": "Check the first step and tell me what you get.", "labels": {d: 2 for d in DIMS}}
    for i, (c, s) in enumerate([("d1", "q1"), ("d1", "q2"), ("d2", "q1"), ("d3", "q3")])
]
ex = pick_examples(rows, 2, seed=1)
case("pick_examples picks distinct dialogue and student turn",
     len(ex) == 2 and ex[0]["student"] != ex[1]["student"])

# 2. wider answer-value leak pattern
c1 = clean_candidate("You'll get 42 if you add them. Check your work.")
c2 = clean_candidate("Check each column before you add them.")
case("answer_value_leak flagged on stated numeric result", "answer_value_leak" in c1["flags"])
case("normal hint is not flagged as answer_value_leak", "answer_value_leak" not in c2["flags"])

# 3. corrected-operand pairs -> soft flag + penalty in ranking
HIST2 = "Student: I wrote 24 in the first row and 18 in the second.\nTutor: Check your addition."
v = make_verifier(HIST2, "")
case("operand_pairs extracts dialogue pairs", frozenset((24.0, 18.0)) in operand_pairs(HIST))
case("verify flags a new operand pair as restates_corrected_values",
     "restates_corrected_values" in v("Try adding 24 and 18 again.")["flags"])
case("verify does not flag a hint with no new operand pair",
     "restates_corrected_values" not in v("Look at the first row again.")["flags"])
case("'second step' is not mistaken for the time unit 'second'",
     v("Check your second step. What did you add?")["ok"])

base = {d: 1.0 for d in DIMS}
ratings = {"identification": 2, "location": 1, "guidance": 1, "actionability": 0}  # weak: loc, guid, act
good = {"identification": 2.0, "location": 2.0, "guidance": 2.0, "actionability": 2.0}
weak_fix = {"identification": 2.0, "location": 2.0, "guidance": 1.0, "actionability": 2.0}  # guidance does not gain
ev = StubEvaluator({"Clean hint.": good, "Paired hint.": good, "orig": base})
verify_stub = lambda text: {"ok": True, "reason": "ok", "flags": ["restates_corrected_values"]} if text == "Paired hint." else {"ok": True, "reason": "ok", "flags": []}
cands = [{"text": "Clean hint.", "flags": []}, {"text": "Paired hint.", "flags": []}]
r = rank_candidates(cands, HIST, ratings, ev, verify_stub, original="orig")
case("verify soft flag is included in the penalty",
     r["chosen"]["text"] == "Clean hint." and any(x["penalty"] > 0 for x in r["ranked"] if x["text"] == "Paired hint."))

# 4. optional stricter per-weak-dimension gain (off by default -> v4 numbers unchanged)
ev2 = StubEvaluator({"Sum-only hint.": weak_fix, "orig": base})
r_v4 = rank_candidates([{"text": "Sum-only hint.", "flags": []}], HIST, ratings, ev2, None, original="orig")
r_strict = rank_candidates([{"text": "Sum-only hint.", "flags": []}], HIST, ratings, ev2, None,
                           original="orig", min_per_weak_gain=0.2)
case("v4 rule accepts a sum gain when no weak dim drops", r_v4["status"] == "pass")
case("stricter rule rejects a candidate with a weak dim below the floor",
     r_strict["status"] == "review_required" and r_strict["reason"] == "no_candidate_improved")

# 5. adaptive retry prompt carries concrete rejection reasons
tpl = load_templates()
msgs = build_g2_retry(HIST, "You should add them.", ratings, tpl,
                      rejections=["verify:ungrounded_numbers:99,12", "hard_flag:possible_answer_leak"])
joined = msgs[1]["content"]
case("retry prompt mentions ungrounded numbers and answer leak",
     "99, 12" in joined and "corrected value" in joined and "Your previous drafts were rejected." in joined)
case("retry_instructions de-duplicates repeated reasons",
     len(retry_instructions(["empty", "empty", "too_long"])) == 2)

# 6. uniform /improve keys on early returns + retry round when configured
res_missing = G.generate_improved_feedback("h", "reply", ratings={**{d: 2 for d in DIMS}, "guidance": None})
res_all_yes = G.generate_improved_feedback("h", "reply", ratings={d: 2 for d in DIMS})
required = {"scores_before", "scores_after", "checks_done", "checks_not_done", "attempts", "retry_used"}
case("early returns expose the same keys as the main path", required <= set(res_missing) and required <= set(res_all_yes))

bad_reply = "You'll get 99."
good_reply = "Check your second step. What did you add?"
gen = StubGenerator([[bad_reply], [good_reply]])
ev3 = StubEvaluator({clean_candidate(good_reply)["text"]: {d: 2.0 for d in DIMS}, "orig": base})
res = G.generate_improved_feedback(HIST, "orig", ratings=ratings, evaluator=ev3, generator=gen,
                                   verify=make_verifier(HIST, "orig"), retry=True)
case("adaptive retry runs a second round after hard rejection",
     res["attempts"] == 2 and res["retry_used"] and res["verification_status"] == "pass"
     and res["improved"] == good_reply and res["retry_reasons"])
case("retry prompt receives the round-1 rejection reason", bool(gen.last_rejections))

print("\nmember8 improvements tests: ALL PASSED")
