"""Builds every figure of the final report from files already in the repo (no hand-typed numbers).
Inputs: results/single_feature_baseline.csv, results/profile_single_feature_baseline.csv, data/processed/{profile_features,
geo_coverage,account_country}.csv, data/processed/monthly_tweets.png, results/splits.csv, results/cross_source_results.csv,
results/report/{cost_curve.png, permutation_importance_model_e.csv}  (the last two come from script 17; 13 and 05 make the rest).
Outputs: results/report/figures/fig1..fig8 PNG. Each figure's numbers are printed.
Colors: bots orange, Italian humans dark blue, American humans light blue, all humans mid blue.
Usage: python src/18_report_figures.py
"""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config

R, P = config.RESULTS, config.PROCESSED
OUT = R / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C = {"bot": "#e8741a", "it_human": "#1f4e8c", "us_human": "#7db3e8", "human": "#4a86c5"}
LABEL = {"bot": "Bots", "it_human": "Italian humans", "us_human": "American humans"}
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


# 1 single-feature accuracy
a, b = pd.read_csv(R / "single_feature_baseline.csv").set_index("feature"), pd.read_csv(R / "profile_single_feature_baseline.csv").set_index("feature")
rows = [("Mention rate (bots vs all humans)", a.loc["mention_rate", "bot vs all humans"], "human"),
        ("Reply rate (bots vs all humans)", a.loc["reply_rate", "bot vs all humans"], "human"),
        ("Retweet rate (bots vs all humans)", a.loc["retweet_rate", "bot vs all humans"], "human"),
        ("Overnight UTC share (bots vs American humans)", a.loc["share_utc_00_06", "bot vs American humans"], "us_human"),
        ("Likes per post (bots vs all humans)", b.loc["favourites_per_status", "bot vs all humans"], "human"),
        ("Hashtag rate (bots vs Italian humans)", a.loc["hashtag_rate", "bot vs E13 humans"], "it_human")]
df1 = pd.DataFrame(rows, columns=["feature", "accuracy", "color"])
print("FIG 1: accuracy of the best single-feature cutoff\n", df1[["feature", "accuracy"]].round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(9, 4.5))
y = range(len(df1))[::-1]
ax.scatter(df1["accuracy"] * 100, list(y), s=110, c=[C[c] for c in df1["color"]], zorder=3)
ax.axvline(95, ls="--", color="grey")
ax.text(95, -0.7, " 95%", color="grey", va="bottom")
for yi, v in zip(y, df1["accuracy"]):
    ax.text(v * 100 + 0.25, yi, f"{v:.1%}", ha="left", va="center", fontsize=10)
ax.set_yticks(list(y), df1["feature"])
ax.set(xlabel="Accuracy using this one feature alone (%)", xlim=(90, 100.5), ylim=(-0.8, len(df1) - 0.4), title="Single-feature accuracy, bots vs humans")
ax.grid(axis="x", alpha=.3)
save(fig, "fig1_single_feature_accuracy.png")

# 2 likes and location
pf = pd.read_csv(P / "profile_features.csv")
never = pf.groupby("source")["favourites_per_status"].apply(lambda s: 100 * (s == 0).mean())  # 0 likes <=> favourites_count == 0
geo = pd.read_csv(P / "geo_coverage.csv").set_index("source")["pct_with_geo"]
geo = {"bot": geo["social_spambots_1"], "it_human": geo["E13"], "us_human": geo["genuine_accounts"]}
order = ["bot", "it_human", "us_human"]
print("\nFIG 2: % of accounts that never like a tweet (n accounts) | % of tweets with a location tag")
for s in order:
    print(f"   {LABEL[s]:<16} {never[s]:6.2f}% (n={int((pf.source == s).sum())}) | {geo[s]:.3f}%")
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for axis, vals, title, yl in [(ax[0], never, "Accounts that never like a tweet", "% of accounts"),
                              (ax[1], geo, "Tweets with a location tag", "% of tweets")]:
    v = [vals[s] for s in order]
    axis.bar([LABEL[s] for s in order], v, color=[C[s] for s in order])
    for i, x in enumerate(v):
        axis.text(i, x, f"{x:.1f}%", ha="center", va="bottom")
    axis.set(title=title, ylabel=yl, ylim=(0, max(v) * 1.15))
    axis.tick_params(axis="x", labelsize=10)
save(fig, "fig2_likes_and_location.png")

# 3, 6 existing charts
shutil.copy(P / "monthly_tweets.png", OUT / "fig3_monthly_tweets.png")
shutil.copy(R / "report" / "cost_curve.png", OUT / "fig6_cost_curve.png")
print("\nFIG 3 / FIG 6: copied data/processed/monthly_tweets.png and results/report/cost_curve.png")

# 4 bot countries
ac = pd.read_csv(P / "account_country.csv")
bc = ac[ac["group"] == "bot"]["country"].value_counts()
names = {"IT": "Italian", "unknown": "Unknown", "US": "US"}
print("\nFIG 4: bots by inferred country\n", bc.to_string())
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ks = [k for k in ["IT", "unknown", "US"] if k in bc.index]
ax.bar([names[k] for k in ks], [bc[k] for k in ks], color=C["bot"])
for i, k in enumerate(ks):
    ax.text(i, bc[k], f"{bc[k]}\n({bc[k] / bc.sum():.1%})", ha="center", va="bottom")
ax.set(ylabel="Bot accounts", xlabel="Inferred country", title=f"Inferred country of the {bc.sum()} bot accounts", ylim=(0, bc.max() * 1.18))
save(fig, "fig4_bot_countries.png")

# 5 test design (sizes from split seed 0)
sp = pd.read_csv(R / "splits.csv")
sz = sp[sp["seed"] == 0]["split"].value_counts()
print("\nFIG 5: accounts per split role (seed 0)\n", sz.to_string())
fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 11), ax.set_ylim(0, 6), ax.axis("off")
ax.text(5.5, 5.75, "Which accounts train the model and which test it (accounts per group from split seed 0)", ha="center", fontweight="bold")
cols = {"Bots": ("bot", "bot"), "Italian humans": ("it_human", "it_human"), "American humans": ("us_human", "us_human")}
ax.text(0.1, 5.05, "", fontsize=10)
for j, (nm, (src, _)) in enumerate(cols.items()):
    ax.text(3.3 + j * 2.6, 5.15, nm, ha="center", color=C[src], fontweight="bold")
rows5 = [("Standard test", {"bot": "train", "it_human": "train", "us_human": "train"}, "test on held-out 30% of each group"),
         ("Test A", {"bot": "train", "it_human": "train", "us_human": "test"}, "unseen humans: American"),
         ("Test B", {"bot": "train", "it_human": "test", "us_human": "train"}, "unseen humans: Italian")]
for i, (nm, role, note) in enumerate(rows5):
    y0 = 3.9 - i * 1.35
    ax.text(0.1, y0 + 0.4, nm, fontweight="bold", va="center")
    for j, src in enumerate(["bot", "it_human", "us_human"]):
        r = role[src]
        n_tr, n_te = sz.get(f"{src}_train", 0), sz.get(f"{src}_test", 0)
        x = 2.1 + j * 2.6
        if nm == "Standard test":
            ax.add_patch(FancyBboxPatch((x, y0), 1.5, 0.8, boxstyle="round,pad=0.02", fc=C[src], ec="k"))
            ax.add_patch(FancyBboxPatch((x + 1.5, y0), 0.7, 0.8, boxstyle="round,pad=0.02", fc="white", ec=C[src], hatch="//", lw=2))
            ax.text(x + .75, y0 + .4, f"train\n{n_tr}", ha="center", va="center", fontsize=10, color="white" if src != "us_human" else "k")
            ax.text(x + 1.85, y0 + .4, f"test\n{n_te}", ha="center", va="center", fontsize=10)
        else:
            n_all = n_tr + n_te
            if r == "train":
                ax.add_patch(FancyBboxPatch((x, y0), 2.1, 0.8, boxstyle="round,pad=0.02", fc=C[src], ec="k"))
                ax.text(x + 1.05, y0 + .4, f"train (train split)\n{n_tr}", ha="center", va="center", fontsize=10, color="white" if src != "us_human" else "k")
            else:
                ax.add_patch(FancyBboxPatch((x, y0), 2.1, 0.8, boxstyle="round,pad=0.02", fc="white", ec=C[src], hatch="//", lw=2))
                ax.text(x + 1.05, y0 + .4, f"never seen in training\ntest on all {n_all}", ha="center", va="center", fontsize=10,
                        bbox=dict(fc="white", ec="none", pad=1))
    ax.text(2.1, y0 - 0.3, note, ha="left", fontsize=10, style="italic")
ax.text(5.5, 0.05, "Test A and B also test the bots held out from training (bot test split).", ha="center", fontsize=10)
save(fig, "fig5_test_design.png")

# 7 time-zone fix (feature set a: UTC hour blocks -> b: shape features), logistic regression
cs = pd.read_csv(R / "cross_source_results.csv")
cs = cs[cs["classifier"] == "logistic"].set_index(["feature_set", "model"])
t7 = pd.DataFrame({"test": ["Test A (unseen: American)", "Test B (unseen: Italian)"], "unseen": ["us_human", "it_human"],
                   "before": [cs.loc[("a", "A"), "unseen_false_positive_rate_mean"], cs.loc[("a", "B"), "unseen_false_positive_rate_mean"]],
                   "after": [cs.loc[("b", "A"), "unseen_false_positive_rate_mean"], cs.loc[("b", "B"), "unseen_false_positive_rate_mean"]]})
print("\nFIG 7: unseen humans wrongly flagged, logistic regression, mean over 20 splits (%)\n", t7[["test", "before", "after"]].round(2).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 4.5))
w = 0.36
for i, r in t7.iterrows():
    ax.bar(i - w / 2, r["before"], w, color="#b9b9b9", edgecolor="k", label="Before: UTC hour blocks" if i == 0 else None)
    ax.bar(i + w / 2, r["after"], w, color=C[r["unseen"]], edgecolor="k", label="After: time-zone-free shape features" if i == 0 else None)
    ax.text(i - w / 2, r["before"], f"{r['before']:.1f}%", ha="center", va="bottom")
    ax.text(i + w / 2, r["after"], f"{r['after']:.1f}%", ha="center", va="bottom")
ax.set_xticks(range(2), t7["test"])
ax.set(ylabel="Unseen humans wrongly flagged (%)", title="Effect of the time-zone fix (logistic regression)", ylim=(0, t7[["before", "after"]].values.max() * 1.2))
ax.legend(frameon=False)
save(fig, "fig7_timezone_fix.png")

# 8 permutation importance, model (e)
pm = pd.read_csv(R / "report" / "permutation_importance_model_e.csv").sort_values("importance_mean")
print("\nFIG 8: model (e) permutation importance (mean AUC drop [2.5%, 97.5%])\n", pm.iloc[::-1].round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(pm["feature"], pm["importance_mean"], xerr=[pm["importance_mean"] - pm["lo"], pm["hi"] - pm["importance_mean"]], color=C["human"], ecolor="k", capsize=2)
ax.axvline(0, color="k", lw=.8)
ax.set(xlabel="Mean drop in ROC-AUC when the feature is shuffled (bars: 2.5-97.5% range over 20 splits)", title="Permutation importance, model (e)")
save(fig, "fig8_feature_importance.png")
print("\nSaved", len(list(OUT.glob("fig*.png"))), "figures to", OUT)
