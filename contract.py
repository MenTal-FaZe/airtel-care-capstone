"""E1: the extraction contract, defined once and used both to write the prompt and to check the reply."""
import json

CONTRACT = {
    "reasoning": {"type": ["string"], "rule": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": ["string"], "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": ["string"], "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": ["boolean"]},
    "amount_inr": {"type": ["number", "null"], "rule": "a boolean is not a number"},
}

TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "null": lambda v: v is None,
    "boolean": lambda v: isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract:", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)    # must stay the last line: the model reads everything after it as the message
    return "\n".join(lines)


def parse(raw):
    """Strict: anything that is not a bare JSON object raises ValueError. No repairing."""
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        v = result[key]
        if not any(TYPE_CHECKS[t](v) for t in rule["type"]):
            problems.append("%s must be %s, got %r" % (key, " or ".join(rule["type"]), v))
        elif "allowed" in rule and v not in rule["allowed"]:
            problems.append("%s must be one of %s, got %r" % (key, ", ".join(rule["allowed"]), v))
    return problems


if __name__ == "__main__":
    ok = {"reasoning": "x.", "customer_name": None, "product": None, "issue_type": "billing", "urgency": "low",
          "refund_requested": False, "amount_inr": None}
    assert check(ok) == []
    assert check({**ok, "urgency": "high"}) and check({**ok, "amount_inr": True}) and check({k: ok[k] for k in list(ok)[:-1]})
    for bad in ["```json\n{}\n```", "[1]", "Sure!"]:
        try:
            parse(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("contract self-test ok")
