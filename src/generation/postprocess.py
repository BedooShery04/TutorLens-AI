"""Clean raw LLM output into a candidate tutor reply and flag problems.

Flags never silently fix meaning: they are logged so the ranking step and
Member 7 can see why a candidate was trimmed or rejected.
"""
import re

_ARTIFACT_SPLIT = re.compile(r"\n\s*(#{2,}\s*\w+.*|Tutor response.*|Assistant:.*|Student:.*)", re.I | re.S)
_PREFIX = re.compile(r"^\s*(improved tutor reply|tutor|assistant)\s*:\s*", re.I)
_LEAK_PATTERNS = [
    r"\bthe (correct |final )?answer is\b",
    r"\bthe (correct |final )?(total|result|value|cost|sum)\b.{0,25}\bis\b",
    r"\btherefore,? the\b",
    r"\bso,? the (correct|final|total)\b",
]
# Wider phrasing that states the corrected numeric value outright (errors.md item 1/10).
# Kept as a SOFT flag in rank_candidates.py so the team can decide whether to promote it to a hard veto.
_LEAK_VALUES = [
    r"\byou(?:'ll| will)? (?:should |need to )?(?:get|have)\b.{0,15}[\$£]?\d",
    r"\b(?:it|that|the (?:answer|result|total|value))\s+(?:should|must|will)?\s*(?:be|equals?)\s+[\$£]?\d",
    r"\bwhich\s+(?:equals?|is)\s+[\$£]?\d",
]
_FALSE_PRAISE = re.compile(
    r"\b(absolutely (?:correct|right)|you(?:'re| are) (?:absolutely |exactly )?(?:right|correct|on the right track)|"
    r"well done|great (?:job|thinking|catch)|good job|excellent|perfect|spot on|thank you for catching|exactly right)\b", re.I)
_THIRD_PERSON = re.compile(r"\b(the|this) student\b", re.I)
_COMPUTES = re.compile(r"=\s*[\$£]?\s*\d")


def strip_latex(text):
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$\$", "", text)
    text = text.replace("\\times", "×").replace("\\div", "÷").replace("\\cdot", "×")
    text = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", text)
    return text.replace("\\$", "$")


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def clean_candidate(raw, max_sentences=3, max_words=45):
    """Return {"text": str, "flags": [..]}. Empty text means the candidate is unusable."""
    flags = []
    text = raw or ""
    m = _ARTIFACT_SPLIT.search(text)
    if m:
        text = text[: m.start()]
        flags.append("artifact_cut")
    text = strip_latex(text)
    text = re.sub(r"^\s*[-*•]\s+|^\s*\d+\.\s+", "", text, flags=re.M)        # list markers
    text = re.sub(r"\*\*|__|`", "", text)                                      # markdown marks
    text = _PREFIX.sub("", text.strip())
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 1 and text[0] in "\"“'" and text[-1] in "\"”'":
        text = text[1:-1].strip()
    elif text[:1] in "\"“" and text.count('"') + text.count("“") + text.count("”") == 1:
        text = text[1:].strip()

    if text and text[-1] not in ".?!\"”":
        sents = split_sentences(text)
        flags.append("truncated")
        text = " ".join(sents[:-1]) if len(sents) > 1 else ""
    if not text:
        flags.append("empty")
        return {"text": "", "flags": flags}
    text = text[0].upper() + text[1:]
    if len(split_sentences(text)) > max_sentences or len(text.split()) > max_words:
        flags.append("too_long")  # the prompt rule is "under 45 words"; now enforced, not only requested
    if any(re.search(p, text, re.I) for p in _LEAK_PATTERNS):
        flags.append("possible_answer_leak")
    if any(re.search(p, text, re.I) for p in _LEAK_VALUES):
        flags.append("answer_value_leak")
    if _FALSE_PRAISE.search(text):
        flags.append("praise_check")
    if _THIRD_PERSON.search(text):
        flags.append("third_person")
    if _COMPUTES.search(text):
        flags.append("computes_result")
    return {"text": text, "flags": flags}


def dedupe(cands):
    """Drop candidates whose normalized text repeats an earlier one."""
    seen, out = set(), []
    for c in cands:
        # keep math symbols: "x+2" and "x-2" are different replies
        key = re.sub(r"[.,;:!?\"'“”’]", "", c["text"].lower())
        key = re.sub(r"\s+", " ", key).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(c)
    return out


def clean_original(reply):
    """Clean the ORIGINAL reply before it goes into a prompt (some Phi-3 rows contain generation artifacts)."""
    text = reply or ""
    m = _ARTIFACT_SPLIT.search(text)
    if m:
        text = text[: m.start()]
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    return text
