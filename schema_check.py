from collections import Counter
import pandas as pd

MISSING = {"", "NA", "null", "None"}

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def is_missing(v):
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() in MISSING


def safe_int(v):
    try:
        return int(str(v).strip())
    except (ValueError, TypeError):
        return None


def safe_float(v):
    try:
        return float(str(v).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    problems = []
    for field, rule in schema.items():
        raw = record.get(field)
        if is_missing(raw):
            if rule.get("required"):
                problems.append((field, "required"))
            continue
        t = rule["type"]
        v = safe_int(raw) if t == "int" else safe_float(raw) if t == "float" else str(raw)
        if v is None:
            problems.append((field, "type"))
            continue
        if "min" in rule and v < rule["min"]:
            problems.append((field, "min"))
        if "max" in rule and v > rule["max"]:
            problems.append((field, "max"))
        if "allowed" in rule and v not in rule["allowed"]:
            problems.append((field, "allowed"))
    return problems


def write_validation_report(raw, clean, path="outputs/validation_report.csv"):
    out = []
    for stage, df in (("raw", raw), ("clean", clean)):
        cnt, bad = Counter(), 0
        for rec in df.to_dict("records"):
            v = validate_record(rec, SCHEMA)
            cnt.update(v)
            bad += bool(v)
        out += [(stage, f, r, n) for (f, r), n in sorted(cnt.items())]
        out.append((stage, "ALL", "rows_with_any_violation", bad))
    pd.DataFrame(out, columns=["stage", "field", "rule", "violations"]).to_csv(path, index=False)