import json
import pandas as pd

URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}

ext = pd.read_csv("outputs/extraction_results.csv")
ext = ext[ext["status"] == "accepted"][["ticket_id", "urgency", "issue_type"]]          # 293 rows
tk = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
sc = pd.read_csv("outputs/churn_scores.csv")                                           # Part D
feat = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

q = (ext.merge(tk, on="ticket_id").merge(sc, on="subscriber_id").merge(feat, on="subscriber_id"))
q["u_key"] = q["urgency"].map(URGENCY)
q["b_key"] = q["risk_band"].map(BAND)

urgency_only = q.sort_values(["u_key", "created_at", "ticket_id"]).head(25)
risk_aware = q.sort_values(["u_key", "b_key", "created_at", "ticket_id"]).head(25)


def churn_rate(queue):
    subs = queue.drop_duplicates("subscriber_id")             # distinct subscribers
    return float(subs["churned"].mean()), len(subs)


base = float(feat["churned"].mean())
u_rate, u_n = churn_rate(urgency_only)
r_rate, r_n = churn_rate(risk_aware)

risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
    "outputs/priority_queue.csv", index=False)
with open("outputs/queue_evaluation.json", "w") as f:
    json.dump({"base_churn_rate": round(base, 4),
               "urgency_only_distinct_subscribers": u_n,
               "urgency_only_churn_rate": round(u_rate, 4),
               "risk_aware_distinct_subscribers": r_n,
               "risk_aware_churn_rate": round(r_rate, 4),
               "risk_aware_lift": round(r_rate / base, 2),
               "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())},
              f, indent=2)
print(len(q), base, u_n, u_rate, r_n, r_rate, r_rate / base)