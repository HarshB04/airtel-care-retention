import os
import sqlite3
import pandas as pd


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load(con):
    pd.read_csv("data/plans.csv").to_sql("plans", con, if_exists="append", index=False)
    pd.read_csv("data/agents.csv").to_sql("agents", con, if_exists="append", index=False)
    s = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    s = s.drop(columns=["tenure_months_imputed", "monthly_charges_inr_imputed",
                        "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"])
    s["autopay"] = (s["autopay"] == "Yes").astype(int)
    for c in ("tenure_months", "support_calls_30d", "retention_offer_declined", "churned"):
        s[c] = s[c].astype(int)
    s["monthly_charges_inr"] = s["monthly_charges_inr"].astype(float)
    for c in ("signup_date", "cancellation_reason"):
        s[c] = s[c].astype(object).where(s[c] != "", None)      # empty -> NULL
    s.to_sql("subscribers", con, if_exists="append", index=False)
    pd.read_csv("data/clean/tickets.csv").to_sql("tickets", con, if_exists="append", index=False)
    pd.read_csv("data/clean/monthly_usage.csv").to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()


BASE = dict(subscriber_id="S9001", name="Test User", phone="9000000001", city="Delhi", plan_id="P01",
            contract="month-to-month", tenure_months=10, monthly_charges_inr=299.0, support_calls_30d=0,
            autopay=0, signup_date=None, cancellation_reason=None, retention_offer_declined=0, churned=0)


def insert_sub(con, **over):
    d = {**BASE, **over}
    cols = ", ".join(d)
    ph = ", ".join(":" + k for k in d)
    con.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (cols, ph), d)


def attempt(con, name, fn):
    try:
        fn()
        raised, msg = False, ""
    except sqlite3.IntegrityError as e:
        raised, msg = True, str(e)
    con.rollback()
    return {"test": name, "raised": raised, "message": msg}


def main():
    if os.path.exists("data/care.db"):
        os.remove("data/care.db")
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())
    load(con)
    counts = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0])
              for t in ("plans", "subscribers", "agents", "tickets", "monthly_usage")]
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

    phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    res = [
        attempt(con, "fk_unknown_plan", lambda: insert_sub(con, plan_id="P99")),
        attempt(con, "pk_duplicate", lambda: insert_sub(con, subscriber_id="S0001")),
        attempt(con, "unique_phone", lambda: insert_sub(con, phone=phone)),
        attempt(con, "not_null_name", lambda: insert_sub(con, name=None)),
        attempt(con, "fk_unknown_subscriber", lambda: con.execute(
            "INSERT INTO tickets VALUES ('T9999','S9999','2026-10-01T10:00:00','billing','app','Low','Delhi','A01',5.0,'x')")),
    ]
    # defaults: omit country and support_calls_30d
    con.execute("""INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,
                   monthly_charges_inr,autopay,retention_offer_declined,churned)
                   VALUES ('S9002','Def Test','9000000002','Delhi','P01','one-year',5,299,0,0,0)""")
    c, k = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S9002'").fetchone()
    con.rollback()
    res.append({"test": "defaults", "raised": False, "message": "country=%s;support_calls_30d=%s" % (c, k)})
    pd.DataFrame(res).to_csv("outputs/constraint_tests.csv", index=False)
    print(counts)
    print(pd.DataFrame(res))


if __name__ == "__main__":
    main()