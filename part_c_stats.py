import json
import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

tickets = pd.read_csv("data/clean/tickets.csv")
closed = tickets[tickets["resolution_hours"].notna()].copy()      # keeps file row order
x = closed["resolution_hours"]
n, mean = len(x), x.mean()
s, sd_pop = x.std(ddof=1), x.std(ddof=0)
q1, q3 = x.quantile(0.25), x.quantile(0.75)


def t_two_sided(t, df):
    return float(2 * stats.t.sf(abs(t), df))


def decision(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


# ---- Task 1: descriptives and outliers
pd.DataFrame({"metric": ["n", "mean", "median", "std_sample", "std_population", "skew", "q1", "q3"],
              "value": [n, mean, x.median(), s, sd_pop, x.skew(), q1, q3]}).round(4).to_csv(
    "outputs/descriptives.csv", index=False)

iqr = q3 - q1
rows = [("iqr", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
rows.append(("zscore", 3, int((((x - mean) / sd_pop).abs() > 3).sum())))
pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)

# ---- Task 2: sampling and CLT
srs = closed.sample(400, random_state=7)
strat = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
conv = closed.sort_values(["city", "ticket_id"]).head(400)
pop_share = closed["city"].value_counts(normalize=True)


def tvd(sample):
    sh = sample["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
    return 0.5 * float((sh - pop_share).abs().sum())


pd.DataFrame([(name, len(smp), abs(smp["resolution_hours"].mean() - mean), tvd(smp))
              for name, smp in (("srs", srs), ("stratified", strat), ("convenience", conv))],
             columns=["method", "n", "mean_error", "city_tvd"]).round(4).to_csv(
    "outputs/sampling.csv", index=False)

values = x.to_numpy()
rng = np.random.default_rng(42)
means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
emp, theo = float(means.std(ddof=1)), float(sd_pop / np.sqrt(50))
with open("outputs/clt.json", "w") as f:
    json.dump({"empirical_sd_of_means": emp, "theoretical_se": theo, "ratio": emp / theo,
               "skew_of_means": float(pd.Series(means).skew()), "skew_of_population": float(x.skew())},
              f, indent=2)

# ---- Task 3: five hypothesis tests
tests = []

t1 = (mean - 24) / (s / np.sqrt(n))
tests.append(("T1", "One-sample: mean resolution time = 24 h", t1, n - 1, t_two_sided(t1, n - 1)))

dow = pd.to_datetime(closed["created_at"]).dt.day_of_week
wd, we = x[dow < 5], x[dow >= 5]
t2 = (wd.mean() - we.mean()) / np.sqrt(wd.var(ddof=1) / len(wd) + we.var(ddof=1) / len(we))
df2 = len(wd) + len(we) - 2
tests.append(("T2", "Two-sample: weekday vs weekend mean resolution time", t2, df2, t_two_sided(t2, df2)))

ag = pd.read_csv("data/agents.csv")
d = (ag["hours_before"] - ag["hours_after"]).to_numpy()
t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
tests.append(("T3", "Paired: hours_before - hours_after = 0 for the 30 agents", t3, len(d) - 1,
              t_two_sided(t3, len(d) - 1)))

metro = closed[closed["city"].isin(METROS)]
F, p4 = stats.f_oneway(*[metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS])
tests.append(("T4", "One-way ANOVA: equal mean resolution time in 4 metros", F, len(METROS) - 1, p4))

chi2, p5, dof5, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
tests.append(("T5", "Chi-square: channel mix independent of city (4 metros)", chi2, dof5, p5))

out = pd.DataFrame(tests, columns=["test_id", "description", "statistic", "df", "p_value"])
out["decision"] = out["p_value"].map(decision)
out["statistic"] = out["statistic"].astype(float).round(4)
out.to_csv("outputs/hypothesis_tests.csv", index=False)

# ---- Task 4: confidence intervals and error rates
ci = []
for c in METROS:
    g = metro.loc[metro["city"] == c, "resolution_hours"]
    m, se = g.mean(), g.std(ddof=1) / np.sqrt(len(g))
    tcrit = stats.t.ppf(0.975, len(g) - 1)
    ci.append((c, len(g), m, m - tcrit * se, m + tcrit * se))
pd.DataFrame(ci, columns=["city", "n", "mean", "ci_low", "ci_high"]).round(2).to_csv(
    "outputs/confidence_intervals.csv", index=False)

er = []
for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    pop = values - values.mean() + true_mean
    rng = np.random.default_rng(11)                      # fresh generator per scenario
    crit = stats.t.ppf(0.975, size - 1)
    rejects = 0
    for _ in range(2000):
        smp = rng.choice(pop, size=size, replace=True)
        t = (smp.mean() - 24) / (smp.std(ddof=1) / np.sqrt(size))
        rejects += abs(t) > crit
    er.append((true_mean, size, rejects / 2000))
pd.DataFrame(er, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
    "outputs/error_rates.csv", index=False)
print("part C done")