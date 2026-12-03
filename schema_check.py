"""Schema validator for subscriber records. Reports violations, never normalises."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def safe_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


CONVERT = {"int": safe_int, "float": safe_float, "str": lambda v: v}


def validate_record(record, schema=SCHEMA):
    """Return a list of (field, rule) pairs that the record breaks."""
    problems = []
    for field, rule in schema.items():
        v = record.get(field)
        if v is None or str(v).strip() in MISSING:
            if rule.get("required"):
                problems.append((field, "required"))
            continue
        x = CONVERT[rule["type"]](v)
        if x is None:
            problems.append((field, "type"))
            continue
        if "min" in rule and x < rule["min"]:
            problems.append((field, "min"))
        if "max" in rule and x > rule["max"]:
            problems.append((field, "max"))
        if "allowed" in rule and x not in rule["allowed"]:
            problems.append((field, "allowed"))
    return problems


if __name__ == "__main__":
    assert validate_record({"subscriber_id": "S1", "plan_id": "P01", "contract": "One-Year", "tenure_months": "x",
                            "monthly_charges_inr": "-5", "support_calls_30d": "NA", "autopay": "Yes"}) == [
        ("contract", "allowed"), ("tenure_months", "type"), ("monthly_charges_inr", "min"), ("support_calls_30d", "required")]
    print("schema_check self-test ok")
