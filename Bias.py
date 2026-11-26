import numpy as np
import matplotlib.pyplot as plt
import glob as glob
from IPython import embed
import pandas as pd
import os
from scipy import stats
import warnings
from scipy.stats import binomtest

# Warnungen bei Division durch 0 (konstante Shuffles) unterdrücken
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message="invalid value encountered in divide"
)

CROWS = {
    "Daisy": "Crow A",
    "Lilly": "Crow B",
    "Edgar": "Crow C",
    "Yoshi": "Crow D",
}

BIAS = {
    "Clever-Hans": "Default",
    "Blind": "Blind",
}

conds = ["all", "Food", "Pretend"]

# COLORS
dblue = "#293465"
dorange = "#D98A33"
lblue = "#587DA2"
lorange = "#CDB9A5"
grey = "#888888"
dburnt = "#B9573C"
lburnt = "#D99A80"


COLORS = {
    "All": grey,
    "Food": dblue,
    "Pretend": dorange,
    "Task 1": dburnt,
    "Task 2": lburnt,
    "Task 3": grey,
}


rng = np.random.default_rng(42)
N_PERM = 10000
K = 1  # Blocklänge in Trials (K=1 -> normaler Trial-Permutationstest)

font_size = 14
fig_size = (12, 8)


def style_axes(ax, lw=2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.tick_params(axis="both", width=lw, labelsize=font_size)
    ax.xaxis.label.set_fontsize(font_size)
    ax.yaxis.label.set_fontsize(font_size)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.title.set_fontsize(font_size)
    ax.title.set_fontweight("bold")
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def tnum(t):
    return int("".join(ch for ch in str(t) if ch.isdigit()))


def run_binom(df, groups, label="group"):
    """Binomialtest gegen 50 % pro Krähe, Tag und Gruppe.
    Holm-Korrektur pro Krähe über alle Tage x Gruppen."""
    out = []
    for (c, day, grp), g in df[df["group"].isin(groups)].groupby(
        ["crow", "day", "group"]
    ):
        k, n = int(g["a1"].sum()), len(g)
        out.append(
            {
                "crow": c,
                "day": day,
                label: grp,
                "k": k,
                "n": n,
                "pct": 100 * k / n,
                "p": binomtest(k, n, 0.5).pvalue,
            }
        )
    out = pd.DataFrame(out)
    out["p_holm"] = out.groupby("crow")["p"].transform(lambda s: holm(s.values))
    return out


def stars_bin(p):
    # leer bei n.s., damit der Plot nicht überladen wird
    return "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else ""


def perm_test_block(a, b, k=K, n_perm=N_PERM):
    """Blockpermutation: aufeinanderfolgende Trials (Länge k) bleiben zusammen.
    a, b: 0/1-Arrays in Trial-Reihenfolge. Statistik: Differenz der Anteile (a - b).
    Unter H0 sind die Task-Labels der Blöcke austauschbar."""
    a = np.asarray(a)
    b = np.asarray(b)
    obs = a.mean() - b.mean()

    def chunks(x):
        return [(x[i : i + k].sum(), len(x[i : i + k])) for i in range(0, len(x), k)]

    allc = np.array(chunks(a) + chunks(b), dtype=float)  # Spalten: Summe, Länge
    na = len(chunks(a))
    tot_s, tot_n = allc[:, 0].sum(), allc[:, 1].sum()

    # alle Permutationen auf einmal: zufällig na Blöcke als "a" ziehen
    order = rng.random((n_perm, len(allc))).argsort(axis=1)[:, :na]
    s_a = allc[order, 0].sum(axis=1)
    n_a = allc[order, 1].sum(axis=1)
    n_b = tot_n - n_a
    stat = s_a / n_a - (tot_s - s_a) / n_b

    count = np.sum(np.abs(stat) >= abs(obs) - 1e-12)
    return obs, (count + 1) / (n_perm + 1)


def holm(p):
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1, running)
    return adj


def stars(p):
    return "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."


def run_day_tests(df, groups, base="Task 3", label="group"):
    """Pro Krähe und Tag: jede Gruppe gegen die Baseline desselben Tages.
    Holm-Korrektur pro Krähe über alle Tage x Vergleiche."""
    out = []
    for (c, day), g in df.groupby(["crow", "day"]):
        b = g.loc[g["group"] == base, "a1"].values
        for grp in groups:
            x = g.loc[g["group"] == grp, "a1"].values
            if len(x) == 0 or len(b) == 0:
                continue
            diff, p = perm_test_block(x, b)
            out.append(
                {
                    "crow": c,
                    "day": day,
                    label: grp,
                    "n_x": len(x),
                    "n_base": len(b),
                    "diff_pct": 100 * diff,
                    "p": p,
                }
            )
    out = pd.DataFrame(out)
    out["p_holm"] = out.groupby("crow")["p"].transform(lambda s: holm(s.values))
    return out


# ---------------------------------------------------------------------------
# Dateien nach Krähen sortieren
# ---------------------------------------------------------------------------
crow_A = []
crow_B = []
crow_C = []
crow_D = []

datasets = glob.glob("GP_crow/data/*")

for d in datasets:
    name = os.path.basename(d)
    name = os.path.splitext(name)[0]
    crow, day = name.split("_")
    crow = CROWS[crow]

    if crow == "Crow A":
        crow_A.append(d)
    elif crow == "Crow B":
        crow_B.append(d)
    elif crow == "Crow C":
        crow_C.append(d)
    elif crow == "Crow D":
        crow_D.append(d)

datasets_crows = [crow_A, crow_B, crow_C, crow_D]

# ---------------------------------------------------------------------------
# Aggregierte Tabelle: Anteil Answer == 1 pro Krähe, Tag, Task
# ---------------------------------------------------------------------------
rows = []

for dataset in datasets_crows:
    sample_name = os.path.basename(dataset[0])
    crow_key = os.path.splitext(sample_name)[0].split("_")[0]
    crow_name = CROWS[crow_key]

    for d in dataset:
        crow, day = os.path.splitext(os.path.basename(d))[0].split("_")
        file = pd.read_csv(d)
        answer = file["Answer"].astype(int)

        for t in file["Task"].unique():
            mask = file["Task"] == t
            rows.append(
                {
                    "crow": crow_name,
                    "day": day,
                    "task": t,
                    "side1": 100 * (answer[mask] == 1).sum() / mask.sum(),
                }
            )

result = pd.DataFrame(rows)
result["day"] = result["day"].astype(int)
result = result.sort_values(["crow", "day", "task"])

crows = sorted(result["crow"].unique())
tasks = sorted(result["task"].unique())


# ---------------------------------------------------------------------------
# Trial-Daten (einmal einlesen, Reihenfolge der Trials bleibt erhalten)
# ---------------------------------------------------------------------------

frames = []
for dataset in datasets_crows:
    for d in dataset:
        crow_key, day = os.path.splitext(os.path.basename(d))[0].split("_")
        f = pd.read_csv(d)
        f["crow"] = CROWS[crow_key]
        f["day"] = int(day)
        f["task_n"] = f["Task"].map(tnum)
        f["cond"] = f["Food"].astype(str).str.strip().str.lower()
        f["a1"] = (f["Answer"].astype(int) == 1).astype(int)
        frames.append(f[["crow", "day", "task_n", "cond", "a1"]])
trials = pd.concat(frames, ignore_index=True)

# Gruppe nach Task
trials["group"] = trials["task_n"].map({1: "Task 1", 2: "Task 2", 3: "Task 3"})

# Gruppe nach Condition: Food / Pretend aus Task 1+2, Baseline = Task 3
print(trials.loc[trials["task_n"].isin([1, 2]), "cond"].unique())  # Kontrolle
trials_c = trials.copy()
trials_c["group"] = None
trials_c.loc[
    trials_c["task_n"].isin([1, 2]) & (trials_c["cond"] == "food"), "group"
] = "Food"
trials_c.loc[
    trials_c["task_n"].isin([1, 2]) & (trials_c["cond"] == "pretend"), "group"
] = "Pretend"
trials_c.loc[trials_c["task_n"] == 3, "group"] = "Task 3"
trials_c = trials_c.dropna(subset=["group"])


# BINOMIAL TEST PLOT 1

# Task 1, 2, 3 gegen 50 %
bin_tasks = run_binom(trials, ["Task 1", "Task 2", "Task 3"], label="task")
bin_tasks["task"] = bin_tasks["task"].str[-1].astype(int)
print(bin_tasks)

# ---------------------------------------------------------------------------
# PLOT 1: Linien, ein Panel pro Krähe
# ---------------------------------------------------------------------------
# fig, axes = plt.subplots(1, len(crows), figsize=(4 * len(crows), 4), sharey=True)
fig, axes = plt.subplots(2, 2, figsize=fig_size, sharey=True, layout="constrained")
axes = axes.flatten()

for ax, c in zip(axes, crows):
    sub = result[result["crow"] == c]
    for t in tasks:
        s = sub[sub["task"] == t]
        ax.plot(
            s["day"],
            s["side1"],
            marker="o",
            lw=3,
            color=COLORS[f"{t}"],
            label=f"{t}",
        )
        # Binomialtest gegen 50 % (Holm pro Krähe): Sterne über dem Punkt
        for _, r in s.iterrows():
            rowb = bin_tasks[
                (bin_tasks["crow"] == c)
                & (bin_tasks["day"] == r["day"])
                & (bin_tasks["task"] == tnum(t))
            ]
            if len(rowb):
                st = stars_bin(rowb["p_holm"].iloc[0])
                if st:
                    ax.annotate(
                        st,
                        (r["day"], r["side1"]),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=font_size,
                        color=COLORS[f"{t}"],
                    )

    ax.axhline(50, color="grey", linestyle="--", linewidth=1)
    ax.set_title(c)
    if ax in axes[2:]:
        ax.set_xlabel("Day")
    ax.set_ylim(0, 100)

# axes[0].set_ylabel("Side 1 (%)")
# axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")
axes[0].set_ylabel("% Side 1")
axes[2].set_ylabel("% Side 1")  # linke Spalte, untere Zeile
# axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")

for ax in axes:
    style_axes(ax)

# LEGEND
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="outside lower center",
    ncol=len(labels),
    frameon=True,
    fontsize=font_size,
)
plt.savefig("GP_crow/results/bias_tasks_line.png", bbox_inches="tight", dpi=300)
plt.savefig("GP_crow/results/bias_tasks_line.pdf", bbox_inches="tight", dpi=300)

# ---------------------------------------------------------------------------
# Statistik: Blockpermutation pro Krähe und Tag, Holm pro Krähe
# ---------------------------------------------------------------------------
pd.set_option("display.max_rows", None)

# Task 1/2 vs Task 3
tests = run_day_tests(trials, ["Task 1", "Task 2"], label="task")
tests["task"] = tests["task"].str[-1].astype(int)
print(tests)

# Food/Pretend vs Task 3
tests_c = run_day_tests(trials_c, ["Food", "Pretend"], label="cond")
print(tests_c)

# ---------------------------------------------------------------------------
# PLOT 2: Balken nach Task, pro Krähe über die Tage
# ---------------------------------------------------------------------------
crows = sorted(trials["crow"].unique())
# fig, axes = plt.subplots(1, len(crows), figsize=(5 * len(crows), 4), sharey=True)
fig, axes = plt.subplots(2, 2, figsize=fig_size, sharey=True, layout="constrained")
axes = axes.flatten()


axes[0].set_ylabel("% Side 1")
axes[2].set_ylabel("% Side 1")  # linke Spalte, untere Zeile
axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")

width = 0.27
for ax, c in zip(axes, crows):
    sub = trials[trials["crow"] == c]
    days = sorted(sub["day"].unique())
    for j, day in enumerate(days):
        for i, t in enumerate([1, 2, 3]):
            vals = sub.loc[(sub["day"] == day) & (sub["task_n"] == t), "a1"]
            if len(vals) == 0:
                continue
            pct = 100 * vals.mean()
            xpos = j + (i - 1) * width
            ax.bar(
                xpos,
                pct,
                width,
                color=COLORS[f"Task {t}"],
                edgecolor="black",  # Farbe des Rahmens
                linewidth=1,  # Dicke des Rahmens
                label=f"Task {t}" if j == 0 else None,
            )
            if t in (1, 2):
                row = tests[
                    (tests["crow"] == c) & (tests["day"] == day) & (tests["task"] == t)
                ]
                if len(row):
                    ax.text(
                        xpos,
                        pct + 2,
                        stars(row["p_holm"].iloc[0]),
                        ha="center",
                        fontsize=font_size,
                        rotation=90,
                    )
    ax.axhline(50, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(days)))
    ax.set_xticklabels(days)
    ax.set_title(c)
    if ax in axes[2:]:
        ax.set_xlabel("Day")
    ax.set_ylim(0, 110)

# axes[0].set_ylabel("Side 1 (%)")
# axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")
axes[0].set_ylabel("% Side 1")
axes[2].set_ylabel("% Side 1")

for ax in axes:
    style_axes(ax)

# LEGEND
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="outside lower center",
    ncol=len(labels),
    frameon=True,
    fontsize=font_size,
)
plt.savefig("GP_crow/results/bias_tasks.png", bbox_inches="tight", dpi=300)
plt.savefig("GP_crow/results/bias_tasks.pdf", bbox_inches="tight", dpi=300)

# ---------------------------------------------------------------------------
# PLOT 3: Balken nach Condition (Food / Pretend vs Task 3)
# ---------------------------------------------------------------------------
GCOL = {g: COLORS[g] for g in ["Food", "Pretend", "Task 3"]}
crows = sorted(trials_c["crow"].unique())
# fig, axes = plt.subplots(1, len(crows), figsize=(5 * len(crows), 4), sharey=True)
fig, axes = plt.subplots(2, 2, figsize=fig_size, sharey=True, layout="constrained")
axes = axes.flatten()

width = 0.27
for ax, c in zip(axes, crows):
    sub = trials_c[trials_c["crow"] == c]
    days = sorted(sub["day"].unique())
    for j, day in enumerate(days):
        for i, grp in enumerate(["Food", "Pretend", "Task 3"]):
            vals = sub.loc[(sub["day"] == day) & (sub["group"] == grp), "a1"]
            if len(vals) == 0:
                continue
            pct = 100 * vals.mean()
            xpos = j + (i - 1) * width
            ax.bar(
                xpos,
                pct,
                width,
                color=GCOL[grp],
                edgecolor="black",
                linewidth=1,
                label=grp if j == 0 else None,
            )
            if grp in ("Food", "Pretend"):
                row = tests_c[
                    (tests_c["crow"] == c)
                    & (tests_c["day"] == day)
                    & (tests_c["cond"] == grp)
                ]
                if len(row):
                    ax.text(
                        xpos,
                        pct + 2,
                        stars(row["p_holm"].iloc[0]),
                        ha="center",
                        fontsize=font_size,
                        rotation=90,
                    )
    ax.axhline(50, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(days)))
    ax.set_xticklabels(days)
    ax.set_title(c)
    if ax in axes[2:]:
        ax.set_xlabel("Day")
    ax.set_ylim(0, 110)

# axes[0].set_ylabel("Side 1 (%)")
# axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")
axes[0].set_ylabel("% Side 1")
axes[2].set_ylabel("% Side 1")

for ax in axes:
    style_axes(ax)

# LEGEND
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="outside lower center",
    ncol=len(labels),
    frameon=True,
    fontsize=font_size,
)
plt.savefig("GP_crow/results/bias_food.png", bbox_inches="tight", dpi=300)
plt.savefig("GP_crow/results/bias_food.pdf", bbox_inches="tight", dpi=300)
plt.show()
