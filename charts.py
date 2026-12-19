import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    c = _closed(tickets)
    means = c[c["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylim(0, float(means.max()) * 1.15)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f hours on average" % (means.idxmax(), means.max()))
    return fig


def chart_resolution_hist(tickets):
    x = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots()
    ax.hist(x, bins=30)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Tickets")
    ax.set_title("Median %.1f hours, but 1 in 4 tickets takes over %.1f hours"
                 % (x.median(), x.quantile(0.75)))
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes("number").corr()
    # retention_offer_declined is a leak (Part D), so it is left out of the headline finding
    link = corr["churned"].drop(["churned", "retention_offer_declined"], errors="ignore")
    top = link.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, vmin=-1, vmax=1)
    ax.set_title("%s has the strongest link to churn (r = %.2f)" % (top, link[top]))
    return fig