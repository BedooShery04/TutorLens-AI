"""Tests for the v3 fixes (external review): ranking eligibility, verify.py, dedupe, word cap, missing ratings."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from src.generation.postprocess import clean_candidate, dedupe
from src.generation.rank_candidates import rank_candidates
from src.generation.verify import arithmetic_errors, make_verifier

DIMS = ["identification", "location", "guidance", "actionability"]


class Stub:
    """Evaluator stub: scores come from a dict text -> {dim: score}."""
    def __init__(self, table, base):
        self.table, self.base = table, base

    def score(self, history, replies):
        return [self.table.get(t, self.base) for t in replies]


def case(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    assert ok, name


base = {"identification": 1.0, "location": 1.0, "guidance": 1.0, "actionability": 1.0}
ratings = {"identification": 2, "location": 1, "guidance": 1, "actionability": 0}  # weak: loc, guid, act
# A: highest score, but makes guidance (weak) worse.  B: lower score, no regression.
A = {"identification": 2.0, "location": 2.0, "guidance": 0.7, "actionability": 2.0}
B = {"identification": 2.0, "location": 1.4, "guidance": 1.1, "actionability": 1.6}
cands = [{"text": "Candidate A text.", "flags": []}, {"text": "Candidate B text.", "flags": []}]
ev = Stub({"Candidate A text.": A, "Candidate B text.": B, "orig": base}, base)
r = rank_candidates(cands, "h", ratings, ev, None, original="orig")
case("weak-dim regression: A is not chosen, B (eligible) is", r["status"] == "pass" and r["chosen"]["text"] == "Candidate B text.")
r2 = rank_candidates(cands, "h", ratings, ev, None, original="orig", max_weak_drop=1.0)
case("old behaviour reachable with max_weak_drop=1.0 (A chosen)", r2["chosen"]["text"] == "Candidate A text.")
# eligibility-first: best-score candidate violates max_drop on a strong dimension
S = {"identification": 0.2, "location": 2.0, "guidance": 2.0, "actionability": 2.0}  # drops the strong dim by 0.8
ev3 = Stub({"Candidate A text.": S, "Candidate B text.": B, "orig": base}, base)
r3 = rank_candidates(cands, "h", ratings, ev3, None, original="orig")
case("eligibility is checked before ranking", r3["chosen"]["text"] == "Candidate B text.")
none_ok = Stub({"Candidate A text.": A, "Candidate B text.": A, "orig": base}, base)
r4 = rank_candidates(cands, "h", ratings, none_ok, None, original="orig")
case("nobody eligible -> review flag", r4["status"] == "review_required" and r4["reason"] == "no_candidate_improved")

case("8 / 0 = 0 is rejected", bool(arithmetic_errors("8 / 0 = 0")))
case("-2 + 3 = 1 is accepted", arithmetic_errors("-2 + 3 = 1") == [])
case("-2 + 3 = 2 is rejected", bool(arithmetic_errors("-2 + 3 = 2")))
case("1/2 + 1/2 = 1 is accepted", arithmetic_errors("1/2 + 1/2 = 1") == [])
case("chain 5-2+3 = 6 accepted", arithmetic_errors("5-2+3 = 6") == [])
case("chain 5 x 2 x 4 = 20 rejected", bool(arithmetic_errors("5 x 2 x 4 = 20")))
case("variable equation is not judged", arithmetic_errors("x + 2 = 5") == [])
v = make_verifier("Jack is 140 cm tall. Student: 1400 cm = 551 dollars", "")
case("unit not in dialogue (meters) is rejected", not v("Convert 140 cm to meters first.")["ok"])
case("unit in dialogue is fine", v("Check the cm to dollars step.")["ok"])

case("dedupe keeps x+2 and x-2 apart", len(dedupe([{"text": "Try x+2."}, {"text": "Try x-2."}])) == 2)
case("dedupe still removes punctuation-only repeats", len(dedupe([{"text": "Try x+2."}, {"text": "Try x+2"}])) == 1)
long = " ".join(["word"] * 50) + "."
case("more than 45 words -> too_long flag", "too_long" in clean_candidate(long)["flags"])
case("short reply has no too_long flag", "too_long" not in clean_candidate("Check your second step. What did you add?")["flags"])

import src.generation.generate as G  # missing ratings must never be treated as all-Yes
res = G.generate_improved_feedback("h", "reply", ratings={"identification": 2, "location": 2, "guidance": 2, "actionability": None},
                                   generator=None)
case("one missing rating + nothing weak -> review, not 'all Yes'", res["review_required"] and res["reason"].startswith("ratings_missing"))
res = G.generate_improved_feedback("h", "reply", ratings={d: 2 for d in DIMS}, generator=None)
case("all four Yes -> untouched", res["reason"] == "all_dimensions_yes" and not res["review_required"])
print("\nv3 tests: ALL PASSED")
