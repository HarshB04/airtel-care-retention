import hashlib, json, os, random
import numpy as np
import pandas as pd
from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, dedupe_tickets
from schema_check import MISSING, write_validation_report

SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
            "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
            "billing_mismatch", "signup_date_invalid"]


def read_raw():
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def miss(s):
    return s.str.strip().isin(MISSING)


def audit(raw, plans):
    num = lambda c: pd.to_numeric(raw[c].str.strip(), errors="coerce")
    ten, chg, tot = num("tenure_months"), num("monthly_charges_inr"), num("total_billed_inr")
    ok = ten.between(1, 72) & (chg > 0)
    pid = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", raw.drop_duplicates()["subscriber_id"].duplicated().sum()),
        ("missing_tenure_months", miss(raw["tenure_months"]).sum()),
        ("missing_monthly_charges_inr", miss(raw["monthly_charges_inr"]).sum()),
        ("missing_support_calls_30d", miss(raw["support_calls_30d"]).sum()),
        ("missing_plan_id", miss(raw["plan_id"]).sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (ten.notna() & ~ten.between(1, 72)).sum()),
        ("monthly_charges_not_positive", (chg <= 0).sum()),
        ("billing_total_mismatch", (ok & (tot != ten * chg)).sum()),
        ("unparseable_signup_date", pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()),
        ("unknown_plan_id", (pid.ne("") & ~pid.isin(plans["plan_id"])).sum()),
    ]
    pd.DataFrame([(c, int(v)) for c, v in checks], columns=["check", "value"]).to_csv(
        "outputs/audit_report.csv", index=False)


def normalise_text(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].mask(df[c].isin(MISSING))
    return df


def standardise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def dedupe(df):
    n0 = len(df)
    df = df.drop_duplicates()
    exact = n0 - len(df)
    n1 = len(df)
    df = df.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    return df, exact, n1 - len(df)


def reject_plans(df, plans):
    no_plan = df["plan_id"].isna()
    unknown = ~no_plan & ~df["plan_id"].isin(plans["plan_id"])
    rej = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[no_plan, "subscriber_id"], "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"], "reason": "unknown_plan_id"}),
    ])
    return df[~(no_plan | unknown)].copy(), rej


def convert_and_impute(df):
    df = df.copy()
    ten = pd.to_numeric(df["tenure_months"], errors="coerce")
    ten = ten.where(ten.between(1, 72))
    chg = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    chg = chg.where(chg > 0)
    sup = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    tot = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["tenure_months_imputed"] = ten.isna()
    df["monthly_charges_inr_imputed"] = chg.isna()
    df["support_calls_30d_imputed"] = sup.isna()
    df["billing_mismatch"] = ten.notna() & chg.notna() & (tot != ten * chg)
    df["tenure_months"] = ten.fillna(ten.median()).round().astype(int)   # check: is the median whole?
    df["support_calls_30d"] = sup.fillna(sup.median()).round().astype(int)
    df["monthly_charges_inr"] = chg.fillna(chg.groupby(df["plan_id"]).transform("median"))
    for c in ("retention_offer_declined", "churned"):
        df[c] = pd.to_numeric(df[c]).astype(int)
    d = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def clean_subscribers(raw, plans):
    df = standardise(mark_missing(normalise_text(raw)))
    df, exact, stale = dedupe(df)
    df, rej = reject_plans(df, plans)
    df = convert_and_impute(df)
    df = df.sort_values("subscriber_id").reset_index(drop=True)[SUB_COLS]
    return df, rej, exact, stale


def write_and_hash(df):
    df.to_csv("data/clean/subscribers.csv", index=False)
    return hashlib.sha256(open("data/clean/subscribers.csv", "rb").read()).hexdigest()


def imputation_experiment(subs):
    base = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hide = rng.sample(range(len(base)), 200)
    test = base.loc[hide]
    rest = base.drop(index=hide)
    truth = test["monthly_charges_inr"]
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {"global_mean": rest["monthly_charges_inr"].mean(),
             "global_median": rest["monthly_charges_inr"].median()}
    rows = [(k, float((truth - v).abs().mean())) for k, v in preds.items()]
    rows.append(("plan_median", float((truth - test["plan_id"].map(plan_med)).abs().mean())))
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).round(2).to_csv(
        "outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    plans = pd.read_csv("data/plans.csv")
    raw = read_raw()
    audit(raw, plans)

    subs, rej_sub, exact, stale = clean_subscribers(raw, plans)
    h1 = write_and_hash(subs)
    subs2, _, _, _ = clean_subscribers(raw, plans)          # second full run
    h2 = write_and_hash(subs2)
    subs = subs2
    write_validation_report(raw, pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False))

    ids = set(subs["subscriber_id"])
    rows = dedupe_tickets(fetch_all(MockTicketAPI(), sleep=lambda s: None)[0])
    t = pd.DataFrame(rows)
    orphan_t = ~t["subscriber_id"].isin(ids)
    rej_t = pd.DataFrame({"entity": "ticket", "record_id": t.loc[orphan_t, "ticket_id"], "reason": "orphan_subscriber"})
    t = t[~orphan_t].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id")
    t.to_csv("data/clean/tickets.csv", index=False)

    u = pd.read_csv("data/monthly_usage.csv")
    orphan_u = ~u["subscriber_id"].isin(ids)
    rej_u = pd.DataFrame({"entity": "monthly_usage",
                          "record_id": u.loc[orphan_u, "subscriber_id"] + "|" + u.loc[orphan_u, "month"],
                          "reason": "orphan_subscriber"})
    u = u[~orphan_u]
    u.to_csv("data/clean/monthly_usage.csv", index=False)

    pd.concat([rej_sub, rej_t, rej_u]).to_csv("outputs/rejected_rows.csv", index=False)
    log = {"exact_duplicates_dropped": exact, "stale_key_duplicates_dropped": stale,
           "rejected_subscribers": len(rej_sub),
           "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
           "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
           "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
           "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
           "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
           "subscribers_out": len(subs), "tickets_out": len(t), "usage_rows_out": len(u),
           "rejected_tickets": len(rej_t), "rejected_usage_rows": len(rej_u),
           "sha256_run1": h1, "sha256_run2": h2}
    with open("outputs/clean_log.json", "w") as f:
        json.dump(log, f, indent=2)
    imputation_experiment(subs)
    print(log)


if __name__ == "__main__":
    main()