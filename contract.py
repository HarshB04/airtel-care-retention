import json

CONTRACT = {
    "reasoning": {"type": "string"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    parts = ["Write only valid JSON following this contract:", json.dumps(CONTRACT, indent=2)]
    if feedback:
        parts.append(feedback)                      # always before the MESSAGE line
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def parse(raw):
    try:
        obj = json.loads(raw)                       # strict: no repairing, no fence stripping
    except json.JSONDecodeError as e:
        raise ValueError("reply is not parseable JSON (%s)" % e.msg)
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None and rule.get("nullable"):
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
