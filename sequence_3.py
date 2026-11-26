import glob as glob
import os
import warnings
from IPython import embed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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

N_PERMUTATIONS = 1000  # Anzahl der Shuffle-Durchläufe
MAX_LAG = 10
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

# DEF
font_size = 14

plt.rcParams["pdf.fonttype"] = 42  # Text bleibt in der PDF editierbar


def style_axes(ax, lw=2, box=False):
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for side in ("left", "bottom") if not box else ("left", "bottom", "top", "right"):
        ax.spines[side].set_linewidth(lw)
    ax.tick_params(axis="both", width=lw, labelsize=font_size)
    ax.xaxis.label.set_fontsize(font_size)
    ax.yaxis.label.set_fontsize(font_size)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.title.set_fontsize(font_size)
    ax.title.set_fontweight("bold")
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def get_corr_switch(s, a, max_lag=MAX_LAG):
    # vgl aktuelle side mit vorheriger answer
    corr = pd.Series({lag: s.corr(a.shift(lag)) for lag in range(0, max_lag + 1)})
    return corr


def get_corr(s, a, max_lag=MAX_LAG):
    # vgl aktuelle answer mit vorheriger side
    corr = pd.Series({lag: s.shift(lag).corr(a) for lag in range(0, max_lag + 1)})
    return corr


def get_statistic(data):
    df = pd.DataFrame(data)
    mean = df.mean(axis=0)
    sem = df.sem(axis=0)
    return mean, sem


def holm_bonferroni(p_values):
    """Holm-Bonferroni-Korrektur für ein Array/eine Liste von p-Werten."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)

    running_max = 0.0
    for rank, idx in enumerate(order):
        # rank 0 -> Faktor m; rank 1 -> Faktor m-1; ...
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)

    return adjusted


def sig_stars(p):
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))


crow_A = []
crow_B = []
crow_C = []
crow_D = []

datasets = glob.glob("GP_crow/data/*")

# sort for crows and days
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

datasets_sorted = [crow_A, crow_B, crow_C, crow_D]

# --------------------
# Permutationstest & CSV-Export & Plot-Vorbereitung
# --------------------
csv_results = []
plot_data_storage = []

print("Calculating Permutationstests and preparing data...")

for dataset in datasets_sorted:
    if not dataset:
        continue

    sample_name = os.path.basename(dataset[0])
    crow_key = os.path.splitext(sample_name)[0].split("_")[0]
    crow_name = CROWS[crow_key]

    crow_plot_entry = {"crow": crow_name}

    for c in conds:
        real_sessions = []
        for d in dataset:
            file = pd.read_csv(d)
            side = file["Side"].astype(int)
            food_cond = file["Food"]
            answer = file["Answer"].astype(int)

            side_code = side.map({0: 0, 1: -1, 2: 1})
            answer_code = answer.map({0: 0, 1: -1, 2: 1})

            if c != "all":
                mask = food_cond == c
                s = side_code.where(mask)
                a = answer_code.where(mask)
            else:
                s, a = side_code, answer_code

            r_series = get_corr(s, a, max_lag=MAX_LAG)
            real_sessions.append(r_series)

        mean_real, sem_real = get_statistic(real_sessions)

        # Null-Verteilung mit Shuffle für jeden Lag
        null_distributions = {lag: [] for lag in range(MAX_LAG + 1)}

        for _ in range(N_PERMUTATIONS):
            perm_sessions = []
            for d in dataset:
                file = pd.read_csv(d)
                side = file["Side"].astype(int)
                food_cond = file["Food"]
                answer = file["Answer"].astype(int)

                side_code = side.map({0: 0, 1: -1, 2: 1})
                answer_code = answer.map({0: 0, 1: -1, 2: 1})

                if c != "all":
                    mask = food_cond == c
                    s = side_code.where(mask)
                    valid_answers = answer_code[mask].values
                    shuffled_valid = np.random.permutation(valid_answers)

                    a_shuffled = answer_code.copy()
                    a_shuffled[mask] = shuffled_valid
                    a = a_shuffled.where(mask)
                else:
                    s = side_code
                    a = pd.Series(
                        np.random.permutation(answer_code.values),
                        index=answer_code.index,
                    )

                r_perm = get_corr(s, a, max_lag=MAX_LAG)
                perm_sessions.append(r_perm)

            mean_perm, _ = get_statistic(perm_sessions)
            for lag in range(MAX_LAG + 1):
                null_distributions[lag].append(mean_perm[lag])

        # Unkorrigierte p-Werte für alle Lags (0..MAX_LAG) sammeln
        lags = list(range(MAX_LAG + 1))
        raw_p_list = []

        for lag in lags:
            r_val = mean_real[lag]
            if pd.isna(r_val):
                raw_p_list.append(1.0)
                continue

            null_dist = np.array(null_distributions[lag])
            null_dist = null_dist[~np.isnan(null_dist)]

            if len(null_dist) == 0:
                p_val = 1.0
            else:
                p_val = np.mean(np.abs(null_dist) >= np.abs(r_val))

            raw_p_list.append(p_val)

        # Holm-Korrektur über die Lags dieser Krähe & Condition
        holm_p_list = holm_bonferroni(raw_p_list)
        p_values_holm = {}

        for lag, p_raw, p_adj in zip(lags, raw_p_list, holm_p_list):
            r_val = mean_real[lag]
            p_values_holm[lag] = p_adj

            csv_results.append(
                {
                    "Crow": crow_name,
                    "Condition": c,
                    "Lag": lag,
                    "Real_r": r_val,
                    "p_value": p_raw,
                    "p_holm": p_adj,
                    "Significance": sig_stars(p_adj),
                }
            )

        # Im Plotauswertungs-Dictionary ablegen (Holm-korrigierte p-Werte)
        crow_plot_entry[c.lower()] = {
            "mean": mean_real,
            "sem": sem_real,
            "p_values": p_values_holm,
        }

    plot_data_storage.append(crow_plot_entry)

# CSV speichern
df_results = pd.DataFrame(csv_results)
os.makedirs("GP_crow/results", exist_ok=True)
df_results.to_csv("GP_crow/results/permutation_test_results.csv", index=False)
print(f"\nSaved results in 'permutation_test_results.csv'.")

# --------------------
# PLOT
# --------------------
fig, axes = plt.subplots(
    len(plot_data_storage),
    3,
    figsize=(12, 2.8 * len(plot_data_storage)),
    sharex=True,
    sharey=True,
    layout="constrained",
)

for row_idx, res in enumerate(plot_data_storage):
    crow_name = res["crow"]
    ax_a, ax_f, ax_p = axes[row_idx, 0], axes[row_idx, 1], axes[row_idx, 2]

    ax_a.set_ylabel(f"{crow_name}\nr (mean ± SEM)", fontsize=font_size)

    for ax, cond_key, cond_label in zip(
        [ax_a, ax_f, ax_p], ["all", "food", "pretend"], ["All", "Food", "Pretend"]
    ):
        data = res[cond_key]
        mean = data["mean"]
        sem = data["sem"]
        p_vals = data["p_values"]

        bars = ax.bar(
            mean.index,
            mean.values,
            yerr=sem.values,
            capsize=4,
            ecolor="black",
            color=COLORS[cond_label],
            edgecolor="black",
            linewidth=1,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylim(-0.5, 1)

        # Sternchen für Holm-signifikante Lags hinzufügen
        for i, lag in enumerate(mean.index):
            p = p_vals.get(lag, 1.0)
            if p < 0.05:
                sig_text = sig_stars(p)
                val = mean.values[i]
                err = sem.values[i] if not pd.isna(sem.values[i]) else 0
                y_pos = (val + err + 0.03) if val >= 0 else (val - err - 0.06)

                ax.text(
                    lag,
                    y_pos,
                    sig_text,
                    ha="center",
                    va="bottom" if val >= 0 else "top",
                    fontsize=font_size,
                    fontweight="bold",
                )

        if row_idx == 0:
            ax.set_title(cond_label)
        if row_idx == len(plot_data_storage) - 1:
            ax.set_xlabel("Lag")

for ax in axes.flatten():
    style_axes(ax)

plt.savefig("GP_crow/results/sequence_star.png", bbox_inches="tight", dpi=300)
plt.savefig("GP_crow/results/sequence_star.pdf", bbox_inches="tight", dpi=300)
plt.close("all")
