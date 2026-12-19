# Why a 0.01 tolerance: SQLite's ROUND rounds an exact half away from zero, while pandas/NumPy
# round it to the even digit, so the two engines can differ by 0.01 (e.g. S1861 in q08:
# SQLite -15.63 vs pandas -15.62). We compare with abs(a - b) <= 0.01 + 1e-9 because the
# float difference of those two values is 0.010000000000001563, which fails a literal <= 0.01.
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def load_queries():
    parts = re.split(r"^-- name: (\w+)\s*$", open("queries.sql", encoding="utf-8").read(), flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def compare(query, engine, sql_df, other, keys):
    a = sql_df.sort_values(keys).reset_index(drop=True)
    b = other[list(sql_df.columns)].sort_values(keys).reset_index(drop=True)
    ok = len(a) == len(b)
    if ok:
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                ok = ok and bool(np.isclose(a[c].astype(float), b[c].astype(float),
                                            atol=TOL, rtol=0, equal_nan=True).all())
            else:
                ok = ok and bool((a[c].astype(str) == b[c].astype(str)).all())
    return {"query": query, "engine": engine, "rows_sql": len(sql_df), "rows_other": len(other), "match": ok}


def pd_q02(subs, plans):
    return (subs.merge(plans, on="plan_id").groupby("plan_id")
            .agg(subscribers=("subscriber_id", "count"), avg_charges_inr=("monthly_charges_inr", "mean"),
                 churn_rate_pct=("churned", lambda s: 100 * s.mean())).reset_index())


def pd_q03(subs, plans):
    n = subs.groupby("plan_id").size().rename("subscribers").reset_index()
    m = plans[["plan_id", "plan_name"]].merge(n, on="plan_id", how="left")
    m["subscribers"] = m["subscribers"].fillna(0).astype(int)
    return m


def pd_q05(tickets):
    b = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    r = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r),
                          "n_intersect": len(b & r), "n_billing_only": len(b - r)}])


def pd_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean")
    return d[d["row_num"] <= 3].reset_index(drop=True)


def pd_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = g.shift(1)
    u["avg3"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    o = u[u["month"] == "2026-10"].copy()
    o["usage_change_pct"] = ((o["data_gb"] - o["prev"]) / o["prev"] * 100).round(2)
    o["usage_3m_avg_gb"] = o["avg3"].round(2)
    return o.rename(columns={"data_gb": "usage_oct_gb", "prev": "usage_sep_gb"})[
        ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


DUCK_Q07 = """
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr FROM (
  SELECT city, subscriber_id, monthly_charges_inr,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
    RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
    AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
  FROM subs) WHERE row_num <= 3"""

DUCK_Q08 = """
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       100.0 * (data_gb - prev_gb) / prev_gb AS usage_change_pct, avg3 AS usage_3m_avg_gb
FROM (SELECT subscriber_id, month, data_gb,
        LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
        AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg3
      FROM usage) WHERE month = '2026-10'"""


def best_time(fn, repeats=3):
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    qs = load_queries()
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    duckdb.register("subs", subs)
    duckdb.register("usage", usage)
    sql = lambda n: pd.read_csv("outputs/sql_%s.csv" % n)

    rows = [
        compare("q02_plan_summary", "pandas", sql("q02_plan_summary"), pd_q02(subs, plans), ["plan_id"]),
        compare("q03_plan_leftjoin", "pandas", sql("q03_plan_leftjoin"), pd_q03(subs, plans), ["plan_id"]),
        compare("q05_set_operations", "pandas", sql("q05_set_operations"), pd_q05(tickets), ["n_union_all"]),
        compare("q07_top_per_city", "pandas", sql("q07_top_per_city"), pd_q07(subs), ["city", "row_num"]),
        compare("q08_usage_trend", "pandas", sql("q08_usage_trend"), pd_q08(usage), ["subscriber_id"]),
        compare("q07_top_per_city", "duckdb", sql("q07_top_per_city"), duckdb.sql(DUCK_Q07).df(), ["city", "row_num"]),
    ]
    pd.DataFrame(rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(pd.DataFrame(rows))

    unpaged = re.sub(r"LIMIT\s+\d+\s+OFFSET\s+\d+", "", qs["q01_filter"])
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, con)))

    timing = []
    for name, sqltext, pdfn, dsql in (
        ("q07_top_per_city", qs["q07_top_per_city"], lambda: pd_q07(subs), DUCK_Q07),
        ("q08_usage_trend", qs["q08_usage_trend"], lambda: pd_q08(usage), DUCK_Q08),
    ):
        timing.append(("sqlite", name, best_time(lambda: con.execute(sqltext).fetchall())))
        timing.append(("pandas", name, best_time(pdfn)))
        timing.append(("duckdb", name, best_time(lambda: duckdb.sql(dsql).df())))
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).round(5).to_csv(
        "outputs/engine_comparison.csv", index=False)

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")


if __name__ == "__main__":
    main()