"""Pipeline tests with a fake LLM and a fake evaluator (no GPU needed). Run: python tests/test_pipeline.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from src.generation.generate import Generator, generate_improved_feedback
from src.generation.postprocess import clean_candidate
from src.generation.rank_candidates import EvaluatorAdapter, expected_scores, rank_candidates


class FakeGen(Generator):
    def __init__(self, raws):
        super().__init__()
        self.raws = raws

    def raw_candidates(self, messages, seed):
        return self.raws


def fake_evaluator(table):
    """table: reply text -> 4x3 logits."""
    def predict_batch(histories, replies):
        return [table[r] for r in replies]
    return EvaluatorAdapter(predict_batch)


# logits: strong "Yes" on a dim => [0,0,5]; weak "No" => [5,0,0]
YES, NO = [0, 0, 5], [5, 0, 0]
H = "Tutor: 3(x+2)=15\nStudent: 3x+2=15"
RATINGS = {"identification": 2, "location": 0, "guidance": 1, "actionability": 0}

GOOD = "You expanded 3(x+2) incorrectly. What is 3 times 2? Try rewriting the left side."
DROPS_ID = "Try again with the left side."
LEAK = "The correct answer is x = 3."
THIRD = "The student made a mistake in the expansion."
table = {
    "Wrong.": [YES, NO, NO, NO],
    GOOD: [YES, YES, YES, YES],
    DROPS_ID: [NO, YES, YES, YES],
    LEAK: [YES, YES, YES, YES],
    THIRD: [YES, YES, YES, YES],
}

# 1) best candidate selected; leak / third-person hard-rejected; drop in strong dim not chosen
gen = FakeGen([GOOD, DROPS_ID, LEAK, THIRD])
res = generate_improved_feedback(H, "Wrong.", ratings=RATINGS, evaluator=fake_evaluator(table), generator=gen)
assert res["improved"] == GOOD and res["verification_status"] == "pass" and not res["review_required"], res
rej = {r["text"]: r["rejected"] for r in res["G2"]["ranked"]}
assert rej[LEAK].startswith("hard_flag") and rej[THIRD].startswith("hard_flag"), rej

# 2) everything rejected -> review flag, no claimed improvement
res = generate_improved_feedback(H, "Wrong.", ratings=RATINGS, evaluator=fake_evaluator(table),
                                 generator=FakeGen([LEAK, THIRD]))
assert res["improved"] is None and res["review_required"] and res["reason"] == "all_candidates_rejected", res

# 3) evaluator sees no gain -> review flag
flat = {"Wrong.": [YES, NO, NO, NO], GOOD: [NO, NO, NO, NO]}
res = generate_improved_feedback(H, "Wrong.", ratings=RATINGS, evaluator=fake_evaluator(flat), generator=FakeGen([GOOD]))
assert res["improved"] is None and res["reason"] == "no_candidate_improved", res

# 4) no evaluator -> suggestion only, never marked as verified
res = generate_improved_feedback(H, "Wrong.", ratings=RATINGS, generator=FakeGen([GOOD]))
assert res["improved"] is None and res["suggestion_unverified"] == GOOD and res["review_required"], res

# 5) already-perfect reply is left untouched
perfect = {d: 2 for d in RATINGS}
res = generate_improved_feedback(H, "Great hint.", ratings=perfect, generator=FakeGen([GOOD]))
assert res["improved"] == "Great hint." and res["verification_status"] == "no_improvement_needed"

# 6) missing ratings and no evaluator -> clear error
try:
    generate_improved_feedback(H, "x", generator=FakeGen([GOOD]))
    raise SystemExit("expected ValueError")
except ValueError:
    pass

# 7) math verify hook (Member 7) can veto a candidate
res = generate_improved_feedback(H, "Wrong.", ratings=RATINGS, evaluator=fake_evaluator(table),
                                 generator=FakeGen([GOOD, DROPS_ID]),
                                 verify=lambda t: {"ok": t != GOOD, "reason": "bad_math"})
assert res["improved"] != GOOD, res

# 8) softmax expected score sanity
assert abs(expected_scores([[0, 0, 100]] * 4)["location"] - 2) < 1e-6
assert clean_candidate("you've missed a step.")["text"].startswith("You've")

# 9) REGRESSION (bias found on real val run): 1 weak dim + realistic (non-extreme) evaluator scores must still pass.
#    Old code compared evaluator expectations (~1.5) with gold integers (2) -> every strong dim looked "dropped".
R1 = {"identification": 2, "location": 2, "guidance": 2, "actionability": 0}
mid = [0, 1, 2]
t9 = {"Orig reply.": [mid, mid, mid, [2, 1, 0]], GOOD: [mid, mid, mid, [0, 1, 3]]}
res = generate_improved_feedback(H, "Orig reply.", ratings=R1, evaluator=fake_evaluator(t9), generator=FakeGen([GOOD]))
assert res["improved"] == GOOD and not res["review_required"], res

print("pipeline tests: ALL PASSED")
