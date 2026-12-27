"""Unit tests built from REAL outputs Qwen produced in step 2. Run: python tests/test_postprocess.py"""
import sys
from pathlib import Path
from src.generation.postprocess import clean_candidate, dedupe, strip_latex

# 1) LaTeX removed, valid sentence kept
r = clean_candidate("Let me help. Think about multiplying by 2 instead of 10. So, \\( 100 \\times 2 = 200 \\).")
assert "\\(" not in r["text"] and "×" in r["text"] and r["flags"] == ["computes_result"], r

# 2) truncated (cut at max_new_tokens) -> trimmed to last full sentence + flagged
r = clean_candidate("Each ten is like adding a zero. Let's break it down step-by-step: The first digit is")
assert "truncated" in r["flags"] and r["text"].endswith("."), r

# 3) wrapping quotes removed
r = clean_candidate('"Jia, focus on the monthly amount she spends on food."')
assert not r["text"].startswith('"'), r

# 4) Phi-3 style artifact in output is cut
r = clean_candidate("Yes, remember to add 24 and 18.\n\n### Assistant:\nTutor response (maximum one sentence):")
assert r["text"] == "Yes, remember to add 24 and 18." and "artifact_cut" in r["flags"], r

# 5) answer leak flagged
r = clean_candidate("Therefore, the correct answer is 1000. Keep practicing!")
assert "possible_answer_leak" in r["flags"], r

# 6) false praise flagged for review (not deleted)
r = clean_candidate("Absolutely correct! You were close.")
assert "praise_check" in r["flags"], r

# 7) too long
r = clean_candidate("One. Two. Three. Four. Five.")
assert "too_long" in r["flags"], r

# 8) nothing usable -> empty
assert clean_candidate("The first digit is")["text"] == ""

# 9) dedupe
c = [clean_candidate("Check step two."), clean_candidate("check step two!"), clean_candidate("Recompute 3 times 2.")]
assert len(dedupe(c)) == 2

print("postprocess tests: ALL PASSED")

# ---- added from REAL step-3 outputs ----
from src.generation.postprocess import clean_original
assert "third_person" in clean_candidate("The student correctly identified the promotion. Try again.")["flags"]
assert "computes_result" in clean_candidate("So, 5 × 3 = $15. Does that make sense?")["flags"]
assert "praise_check" in clean_candidate("Thank you for catching that. Look at step two again.")["flags"]
assert "praise_check" in clean_candidate("Perfect job catching the mistake earlier.")["flags"]
assert clean_original("Great catch! Remember to double-check.\n\n\n### Assistant:\nTutor response (maximum one sentence):") == "Great catch! Remember to double-check."
good = clean_candidate("Look at your step 2 again. What is 3 times 2?")
assert good["flags"] == [] and good["text"], good
print("added tests: ALL PASSED")
