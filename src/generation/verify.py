"""Independent, rule-based verification of a candidate reply (no LLM, no evaluator needed).

Three checks, both conservative (when in doubt -> reject -> review flag instead of a false improvement):
  1. arithmetic: every simple "a op b = c" written in the candidate must be arithmetically true.
  2. number grounding: every number in the candidate must already appear in the DIALOGUE (or be 0, 1, 2).
     Numbers that appear only in the ORIGINAL tutor reply do not count: if the original already leaked a
     computed value, copying it would repeat the leak. A new number is either an invented fact or a newly computed value, i.e. a possible
     answer leak. Neither is allowed for a hint.
  3. unit grounding: a unit word (cm, meters, dollars, ...) must already appear in the dialogue.
Limits (documented for the report): this does NOT prove pedagogical or logical correctness; the final
judgement still needs the human review sheet / Member 7 when available.
"""
import re

import ast
import operator

_NUM = re.compile(r"(?<![\w.])\$?(\d+(?:,\d{3})*(?:\.\d+)?)")
# whole arithmetic expression on the left of "=", e.g. "-2 + 3", "5-2+3", "(1/2 + 1/2)", "5 x 2 x 4"
_EXPR_EQ = re.compile(r"((?:[(]?\s*-?\s*\$?\d[\d.,]*\s*[)]?\s*[+\-*/×÷x]\s*)+[(]?\s*-?\s*\$?\d[\d.,]*\s*[)]?)\s*=\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
ALWAYS_ALLOWED = {0.0, 1.0, 2.0}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

# Units a hint may only use if the DIALOGUE already uses them (the 3581 case: "convert 140 cm to meters").
_UNITS = ["cm", "centimeter", "centimeters", "meter", "meters", "metre", "metres", "km", "kilometer", "kilometers", "mm",
          "inch", "inches", "foot", "feet", "yard", "yards", "mile", "miles", "kg", "kilogram", "kilograms", "gram", "grams",
          "pound", "pounds", "ounce", "ounces", "liter", "liters", "litre", "litres", "ml", "gallon", "gallons",
          "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "month", "months",
          "year", "years", "dollar", "dollars", "cent", "cents", "percent", "gb", "mb"]
_UNIT_CANON = {u: u.rstrip("s") if u not in ("feet", "inches", "cents") else u for u in _UNITS}
_UNIT_CANON.update({"inches": "inch", "feet": "foot", "cents": "cent", "centimeters": "cm", "centimeter": "cm", "kilometers": "km",
                    "kilometer": "km", "meters": "meter", "metres": "meter", "metre": "meter", "kilograms": "kg", "kilogram": "kg",
                    "liters": "liter", "litres": "liter", "litre": "liter", "dollars": "dollar"})
_UNIT_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True)) + r")(?![A-Za-z])", re.I)
# Ordinals like "second step" / "minute mark" are not unit references. Without this, the unit-grounding
# check wrongly rejected valid hints that said "Check your second step."
_ORDINAL_NOISE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|next)\s+"
    r"(?:step|part|attempt|row|column|number|turn|question|line|paragraph|digit|try|place|half)\b", re.I)
# Two numbers joined by an operation/operand word: "24 and 18", "160 + 320", "3 times 2".
# Used to detect a hint that restates the CORRECTED expression using numbers from the dialogue
# (errors.md item 10). Soft flag by default, because a legitimate hint can also combine two numbers.
_NUM_PAIR = re.compile(
    r"(?<![\w.])\$?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:,?\s*(?:and|plus|minus|times|multiplied\s+by|divided\s+by|[+\-*/×÷x])\s*)"
    r"\$?(\d+(?:,\d{3})*(?:\.\d+)?)(?![\w.])", re.I)


def operand_pairs(text):
    """Unordered pairs of numbers appearing next to each other in an operand expression."""
    return {frozenset((float(a.replace(",", "")), float(b.replace(",", "")))) for a, b in _NUM_PAIR.findall(text or "")}


def numbers(text):
    return {float(m.replace(",", "")) for m in _NUM.findall(text or "")}


def units(text):
    out = set()
    clean = _ORDINAL_NOISE.sub(" ", text or "")
    for m in _UNIT_RE.findall(clean):
        u = m.lower()
        out.add(_UNIT_CANON.get(u, u))
    if "$" in (text or ""):
        out.add("dollar")
    if "%" in (text or ""):
        out.add("percent")
    return out


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Div) and b == 0:
            raise ZeroDivisionError
        return _OPS[type(node.op)](a, b)
    raise ValueError("unsupported")


def evaluate_expression(expr):
    """Safe evaluation of + - * / and parentheses. Raises ZeroDivisionError / ValueError."""
    e = expr.replace("$", "").replace(",", "")
    e = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d(-])", "*", e).replace("÷", "/")
    return _eval(ast.parse(e.strip(), mode="eval"))


def arithmetic_errors(text):
    """Every 'expression = number' in the text must be true. Division by zero is an error.
    Handles negatives, fractions (1/2), chains (5-2+3) and parentheses."""
    bad = []
    for expr, c in _EXPR_EQ.findall(text or ""):
        label = re.sub(r"\s+", "", expr) + "=" + c
        try:
            got = evaluate_expression(expr)
        except ZeroDivisionError:
            bad.append(label + "(division_by_zero)")
            continue
        except Exception:
            continue  # cannot parse safely -> not judged (limit documented)
        if abs(got - float(c.replace(",", ""))) > 0.01:
            bad.append(label)
    return bad


def make_verifier(history, original_reply):
    allowed = numbers(history) | ALWAYS_ALLOWED  # original_reply kept in the signature for API stability
    allowed_units = units(history)
    dialogue_pairs = operand_pairs(history)

    def verify(text):
        flags = []
        bad = arithmetic_errors(text)
        if bad:
            return {"ok": False, "reason": "arithmetic_error:" + ";".join(bad), "flags": flags}
        new = sorted(numbers(text) - allowed)
        if new:
            return {"ok": False, "reason": "ungrounded_numbers:" + ",".join(f"{n:g}" for n in new), "flags": flags}
        new_units = sorted(units(text) - allowed_units)
        if new_units:  # a hint that brings in a unit the dialogue never used is an invented subtask
            return {"ok": False, "reason": "ungrounded_units:" + ",".join(new_units), "flags": flags}
        if operand_pairs(text) - dialogue_pairs:  # combination of dialogue numbers never seen together
            flags.append("restates_corrected_values")
        return {"ok": True, "reason": "ok", "flags": flags}

    return verify
