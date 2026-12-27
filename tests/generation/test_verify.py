"""Run: python tests/test_verify.py"""
import sys
from pathlib import Path
from src.generation.verify import arithmetic_errors, make_verifier, numbers

H = "Tutor: How many dozens? Student: Bruno buys 2 and a half dozens, so 24 + 6 = 30 pens at $3 each. Total 1,512"
v = make_verifier(H, "Check your sum.")
assert v("You added 24 and 6; what should you add to 24?")["ok"]                    # numbers all come from the dialogue
assert not v("Half a dozen is 6, so 24 + 12 = 36 pens.")["ok"]                       # new number = possible leak
assert "arithmetic_error" in v("Note that 24 + 6 = 31.")["reason"]                   # wrong arithmetic
assert arithmetic_errors("2 x 12 = 24 and 10/2 = 5 and 100 * 2 = 200") == []
assert numbers("$1,512 and 3.5 and x2") == {1512.0, 3.5}
v2 = make_verifier(H, "So 24 + 18 = 42 pens in total.")  # leaky ORIGINAL reply: 18 and 42 are not in the dialogue
assert not v2("You should get 42 pens, so check 24 + 18.")["ok"]
print("verify tests: ALL PASSED")
