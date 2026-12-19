import json
import pandas as pd
from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

ISSUE_MAP = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
             "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    feedback, chars, last = "", 0, ("parse", "")
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            last = ("parse", str(e))
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "result": result,
                        "reason": "", "chars": chars}
            last = ("validation", "; ".join(problems))
        feedback = "Your previous response was invalid: %s. Return only the JSON object." % last[1]
    return {"status": "rejected", "attempts": max_attempts, "result": None,
            "reason": last[0], "chars": chars}


def main():
    t = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    texts = {r.ticket_id: clean_for_prompt(r.text) for r in t.itertuples()}
    before, after = int(t["text"].str.len().sum()), sum(len(v) for v in texts.values())
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    trade, runs = [], {}
    for m in (1, 2, 3):
        res = {tid: extract(tid, txt, m) for tid, txt in texts.items()}
        runs[m] = res
        acc = sum(r["status"] == "accepted" for r in res.values())
        calls = sum(r["attempts"] for r in res.values())
        trade.append((m, acc, 300 - acc, round(calls / 300, 4), sum(r["chars"] for r in res.values())))
    pd.DataFrame(trade, columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                 "prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv", index=False)

    rows = []
    for tid, r in runs[2].items():
        res = r["result"]
        rows.append((tid, r["status"], r["attempts"], r["reason"],
                     res["issue_type"] if res else "", res["urgency"] if res else ""))
    pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type",
                                "urgency"]).to_csv("outputs/extraction_results.csv", index=False)

    cat = t.set_index("ticket_id")["category"]
    ok = [tid for tid, r in runs[2].items() if r["status"] == "accepted"]
    agree = sum(runs[2][tid]["result"]["issue_type"] == ISSUE_MAP[cat[tid]] for tid in ok) / len(ok)
    with open("outputs/extraction_quality.json", "w") as f:
        json.dump({"accepted": len(ok), "issue_type_agreement": round(agree, 4)}, f, indent=2)
    print(trade)


if __name__ == "__main__":
    main()