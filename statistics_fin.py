import sys, re, glob, os, io, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, f as f_dist, ttest_1samp
from scipy.special import gammaln

from functions import read_csv_robust, clean_file, Aliaser
import config as cfg


# ---------- settings ----------
base   = Path(__file__).resolve().parent.parent
folder = sys.argv[1] if len(sys.argv) > 1 else str(base / "data")
outdir = sys.argv[2] if len(sys.argv) > 2 else str(base / "Protokoll_V2")

EXCLUDE_PREFIX    = "pre_"
EXCLUDE_ZERO_TIME = False         
TASK_LR   = "Task 3"              
LR_LABELS = {1: "left", 2: "right"}   
CHANCE    = 0.5
N_PERM    = 10000
ANOVA_TIME_TRANSFORM = "log1p"   

rng       = np.random.default_rng(1)    
os.makedirs(outdir, exist_ok=True)


# ---------- read in data ----------
# pseudonyms
subj_alias, exp_alias = Aliaser(cfg.PROBANDEN, "Crow"), Aliaser(cfg.EXPERIMENTATOREN, "Experimenter")

# read in csv-files, exclude pre-experiment-files
files = sorted(glob.glob(os.path.join(folder, "*.csv")))
if EXCLUDE_PREFIX:
    files = [f for f in files if not os.path.basename(f).startswith(EXCLUDE_PREFIX)]
frames = []
for f in files:
    stem = os.path.splitext(os.path.basename(f))[0]
    m = re.match(r"^(.*)_(\d+)$", stem)
    if not m: continue
    d = read_csv_robust(f); d.columns = [c.strip().lower() for c in d.columns]
    d = clean_file(d, stem, exp_alias=exp_alias, bias_labels=cfg.BIAS_LABELS)
    d["subject"], d["tag"] = subj_alias(m.group(1)), int(m.group(2))
    frames.append(d)
if not frames:
    sys.exit(f"Keine passenden CSV-Dateien in {folder}")
df = pd.concat(frames, ignore_index=True).rename(columns={"experimenter": "experimentator"})
has_exp = "experimentator" in df.columns and df["experimentator"].notna().any()
if has_exp:
    df["experimentator"] = (df.groupby(["subject", "tag"])["experimentator"]
                              .transform(lambda x: x.ffill().bfill()).astype("string").str.strip())
if has_exp and df["experimentator"].isna().any():
    _miss = sorted({f"{r.subject}_{r.tag}" for r in df.loc[df["experimentator"].isna(), ["subject", "tag"]].itertuples()})
    print("Warnung: kein Experimentator für " + ", ".join(_miss) +
          " – Spalte 'Person' prüfen (zwei Namen?) und ob Bias genau 'Clever-Hans' / 'Blind' lautet.")
df["cond"] = df["bias"] + " / " + df["food"]          # Conditions = Bias x Food (nicht die Spalte "Condition")
df["category"] = np.where(df["side"] == 0, "0", np.where(df["side"].isna() | df["answer"].isna(), "fehlt",
                          np.where(df["side"] == df["answer"], "richtig", "falsch")))
df["correct"]  = (df["category"] == "richtig").astype(float)
df.loc[df["category"].isin(["0", "fehlt"]), "correct"] = np.nan      # side==0 / fehlende Werte -> kein gültiger Trial für %correct
df["links"] = np.where(df["answer"].isin([1, 2]), (df["answer"] == 1).astype(float), np.nan)   # Antwort "links" (Seitenbias)
if EXCLUDE_ZERO_TIME:
    df.loc[df["time_s"] == 0, "time_s"] = np.nan


# ---------- check data ----------
_vals = lambda x: sorted({int(v) if float(v).is_integer() else float(v) for v in x.dropna()})
print("Datencheck (pro Datei): Trials | Side-Werte | Answer-Werte | richtig/falsch/0/fehlt (Trials) | Time_s fehlt")
for (s_, t_), g in df.groupby(["subject", "tag"]):
    _c = g["category"].value_counts()
    print(f"  {s_}_{t_}: {len(g)} | Side {_vals(g.side)} | Answer {_vals(g.answer)} | "
          f"{_c.get('richtig', 0)}/{_c.get('falsch', 0)}/{_c.get('0', 0)}/{_c.get('fehlt', 0)} | {100 * g.time_s.isna().mean():.0f} %")
if df["correct"].notna().sum() == 0 or (df["correct"].dropna() == 0).all():
    sys.exit("WARNUNG: Kein einziger Trial gilt als richtig/gültig – Kodierung von Side/Answer prüfen (müssen Zahlen 1/2 sein). Abbruch.")
print()

# define tasks
tasks      = sorted(df["task"].unique(), key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)])
tasks_main = [t for t in tasks if t != TASK_LR]


# ---------- helper funcs ----------
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for rank, i in enumerate(o):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1, run)
    return adj


def bf10_binomial(k, n, p0=CHANCE):
    """BF10: H1 (p ~ Beta(1,1)) vs. H0 (p = p0)."""
    log_m1 = gammaln(k + 1) + gammaln(n - k + 1) - gammaln(n + 2)
    log_m0 = k * np.log(p0) + (n - k) * np.log(1 - p0)
    return float(np.exp(log_m1 - log_m0))


def evidenz(bf):
    return "H1" if bf > 3 else "H0" if bf < 1 / 3 else "unclear"


def binom_row(k, n, **meta):
    r = binomtest(k, n, CHANCE); ci = r.proportion_ci(method="exact"); bf = bf10_binomial(k, n)
    return dict(**meta, k=k, n=n, pct=100 * k / n, ci95_low=100 * ci.low, ci95_high=100 * ci.high,
                p=r.pvalue, BF10=bf, evidenz=evidenz(bf))


def perm_test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2: return None
    pooled = np.concatenate([a, b]); na = len(a); obs = a.mean() - b.mean(); cnt = done = 0
    while done < N_PERM:                                   # in Blöcken (Speicher)
        m = min(2000, N_PERM - done)
        perm = pooled[np.argsort(rng.random((m, len(pooled))), axis=1)]
        diffs = perm[:, :na].mean(1) - perm[:, na:].mean(1)
        cnt += int(np.sum(np.abs(diffs) >= abs(obs) - 1e-12)); done += m
    return dict(mean_a=a.mean(), mean_b=b.mean(), diff=obs, p_perm=(cnt + 1) / (N_PERM + 1), n_a=len(a), n_b=len(b))


# ---------- A–C, E) permutation tests ----------
CH, BL = cfg.BIAS_LABELS.get("Clever-Hans", "Clever-Hans"), cfg.BIAS_LABELS.get("Blind", "Blind")   
FO, PR = "Food", "Pretend"
SPECS = [  
    ("A Bias | pooled",           "bias", [CH, BL], lambda d: d),
    ("A Bias | Food",          "bias", [CH, BL], lambda d: d[d.food == FO]),
    ("A Bias | Pretend",       "bias", [CH, BL], lambda d: d[d.food == PR]),
    ("B Food/Pretend | pooled",   "food", [FO, PR], lambda d: d),
    (f"B Food/Pretend | {CH}", "food", [FO, PR], lambda d: d[d.bias == CH]),
    (f"B Food/Pretend | {BL}", "food", [FO, PR], lambda d: d[d.bias == BL]),
]
if has_exp:
    SPECS += [("C Experimenter | pooled", "experimentator", None, lambda d: d),
              (f"C Experimenter | {CH}", "experimentator", None, lambda d: d[d.bias == CH]),
              (f"C Experimenter | {BL}",       "experimentator", None, lambda d: d[d.bias == BL])]

def run(analyse, factor, order, d, outcomes, task):
    out = []
    levels = [("alle", d)] + [(f"Day {t}", g) for t, g in d.groupby("tag")]     
    for tag_label, dt in levels:
        for subj, g in dt.groupby("subject"):
            present = [l for l in (order or sorted(g[factor].dropna().unique())) if (g[factor] == l).any()]
            for la, lb in itertools.combinations(present, 2):
                for oc in outcomes:
                    r = perm_test(g.loc[g[factor] == la, oc], g.loc[g[factor] == lb, oc])
                    if r: out.append(dict(analyse=analyse, outcome=oc, task=task, proband=subj,
                                          tag=tag_label, vergleich=f"{la} − {lb}", **r))
    return out

rows = []
for analyse, factor, order, filt in SPECS:
    dd = filt(df)
    for t in tasks:                                         # within Tasks
        rows += run(analyse, factor, order, dd[dd.task == t], ["links", "time_s"] if t == TASK_LR else ["correct", "links", "time_s"], t)
d_main = df[df.task.isin(tasks_main)]                       # E) performance between Tasks
if len(tasks_main) >= 2:
    rows += run("E Tasks | %correct", "task", tasks_main, d_main, ["correct"], "Task-Vergleich")
vgl = pd.DataFrame(rows)
if not vgl.empty:
    vgl["p_holm"] = vgl.groupby(["analyse", "outcome", "tag"])["p_perm"].transform(lambda p: holm(p))   # Holm je Analyse, Outcome und Tag-Ebene
    vgl.round(4).to_csv(os.path.join(outdir, "stats_comparisons.csv"), index=False)
if has_exp and (vgl.empty or not vgl["analyse"].str.startswith("C Experimenter | in").any()):
    print("Hinweis: Experimentator ist vollständig mit Bias konfundiert – 'C gepoolt' entspricht dem Bias-Test; "
          "Vergleiche innerhalb einer Bias-Stufe sind erst möglich, wenn dieselbe Person beide Rollen übernimmt.")


# ---------- D) Task 3: Side preference  ----------
rows = []
d3 = df[(df.task == TASK_LR) & df["answer"].isin(LR_LABELS)]
for s, g0 in d3.groupby("subject"):
    for bed, g in [("gesamt", g0)] + [(c, x) for c, x in g0.groupby("bias")]:       # gesamt und je Bias (Clever-Hans / Blind)
        for label, gg in [*([(f"Tag {t}", x) for t, x in g.groupby("tag")]), ("N = 6 days", g)]:
            k = int((gg["answer"] == 1).sum()); n = len(gg)             # k = Antworten "links" (Answer == 1)
            r = binom_row(k, n, proband=s, bedingung=bed, tag=label)
            r["bevorzugt"] = LR_LABELS[1] if k > n / 2 else LR_LABELS[2] if k < n / 2 else "none"
            r["pct_" + LR_LABELS[1]] = r.pop("pct"); r["k_" + LR_LABELS[1]] = r.pop("k")
            rows.append(r)
seite = pd.DataFrame(rows)
if not seite.empty:
    seite["p_holm"] = seite.groupby(["tag", "bedingung"])["p"].transform(lambda p: holm(p))
    seite.round(4).to_csv(os.path.join(outdir, "stats_task3_side_bias.csv"), index=False)


# ---------- H) ANOVA ----------
# per Crow and Task 1/2: per trial, Type II, codes for effects
# not used in protocol!
def _sum_coding(series):
    levels = sorted(series.dropna().unique(), key=str); X = np.zeros((len(series), len(levels) - 1))
    for i, l in enumerate(levels[:-1]):
        X[:, i] = (series == l).astype(float).to_numpy() - (series == levels[-1]).astype(float).to_numpy()
    return X

def anova_type2(d, y, factors):
    """Multifactorial ANOVA (Type II)."""
    d = d.dropna(subset=[y] + factors)
    factors = [f for f in factors if d[f].nunique() >= 2]
    if not factors or len(d) < 4: return []
    n = len(d); yv = d[y].to_numpy(float); main = {f: _sum_coding(d[f]) for f in factors}; blocks, terms = {}, []
    for r in range(1, len(factors) + 1):
        for combo in itertools.combinations(factors, r):
            blk = main[combo[0]]
            for f in combo[1:]: blk = np.einsum("ni,nj->nij", blk, main[f]).reshape(n, -1)
            blocks[combo] = blk; terms.append(combo)
    def fit(tl):
        X = np.column_stack([np.ones(n)] + [blocks[x] for x in tl]); b = np.linalg.lstsq(X, yv, rcond=None)[0]; res = yv - X @ b
        return float(res @ res), int(np.linalg.matrix_rank(X))
    rss_full, k_full = fit(terms); df_res = n - k_full
    if df_res <= 0 or rss_full <= 0: return []
    out = []
    for T in terms:
        base = [x for x in terms if not set(T) <= set(x)]        # Type II
        r0, k0 = fit(base); r1, k1 = fit(base + [T]); ss, dfT = r0 - r1, k1 - k0
        if dfT <= 0: continue                                     
        F = (ss / dfT) / (rss_full / df_res)
        out.append(dict(effekt=" × ".join(T), df=dfT, df_res=df_res, F=F, p=float(f_dist.sf(F, dfT, df_res)),
                        eta_p2=ss / (ss + rss_full), n=n))
    return out

def transform_time(x):
    return np.log1p(x) if ANOVA_TIME_TRANSFORM == "log1p" else x.rank() if ANOVA_TIME_TRANSFORM == "rank" else x
t_label = "time_s" + (f" ({ANOVA_TIME_TRANSFORM})" if ANOVA_TIME_TRANSFORM else "")

da = df.copy(); da["zeit"] = np.nan
for _, idx in da.groupby(["subject", "task"]).groups.items():           # Transformation per Crow and Task
    da.loc[idx, "zeit"] = transform_time(da.loc[idx, "time_s"]).to_numpy()

rows = []
for (s_, tk), g in da.groupby(["subject", "task"]):
    for r in anova_type2(g, "zeit", ["bias", "food"]):
        rows.append(dict(modell="Time ~ Bias × Food", outcome=t_label, task=tk, proband=s_, **r))
    if has_exp:                                                        
        ge = g.dropna(subset=["experimentator"]); ct = pd.crosstab(ge["experimentator"], ge["bias"]) if len(ge) else None
        crossed = ct is not None and ct.shape[0] >= 2 and ct.shape[1] >= 2 and (ct > 0).all().all()
        for r in anova_type2(ge, "zeit", ["experimentator", "bias"] if crossed else ["experimentator"]):
            rows.append(dict(modell="Time ~ Experimenter" + (" × Bias" if crossed else " (bias-confounded)"),
                             outcome=t_label, task=tk, proband=s_, **r))
anv = pd.DataFrame(rows)
if not anv.empty:
    anv["p_holm"] = anv.groupby(["modell", "task", "effekt"])["p"].transform(lambda p: holm(p))   # Holm über die Probanden
    anv.round(4).to_csv(os.path.join(outdir, "stats_anova.csv"), index=False)

# RM ANOVA --> used in protocol!
def rm_rows(modell, task, outcome, contrasts):
    out = []
    for name, vals in contrasts.items():
        vals = pd.Series(vals).dropna()
        if len(vals) < 2 or vals.std() == 0: continue
        r = ttest_1samp(vals, 0.0)
        out.append(dict(modell=modell, task=task, outcome=outcome, effekt=name, n_probanden=len(vals), mittel_kontrast=vals.mean(),
                        df=1, df_res=len(vals) - 1, F=r.statistic ** 2, p=r.pvalue))
    return out

rows = []
for tk, gt in da.groupby("task"):
    for oc, col in [(t_label, "zeit"), ("correct", "correct"), ("links", "links")]:
        if oc == "correct" and tk == TASK_LR: continue
        cell = gt.pivot_table(index="subject", columns=["bias", "food"], values=col, aggfunc="mean")
        have = lambda *k: all(x in cell.columns for x in k)
        con = {}
        if have((CH, FO), (CH, PR), (BL, FO), (BL, PR)):
            con = {"bias": ((cell[(CH, FO)] + cell[(CH, PR)]) - (cell[(BL, FO)] + cell[(BL, PR)])) / 2,
                   "food": ((cell[(CH, FO)] + cell[(BL, FO)]) - (cell[(CH, PR)] + cell[(BL, PR)])) / 2,
                   "bias × food": ((cell[(CH, FO)] - cell[(BL, FO)]) - (cell[(CH, PR)] - cell[(BL, PR)])) / 2}
        elif have((CH, FO), (BL, FO)):                                  # Task 3: Food
            con = {"bias": cell[(CH, FO)] - cell[(BL, FO)]}
        rows += rm_rows("RM-ANOVA Bias × Food", tk, oc, con)
        if has_exp:                                                     
            ce = gt.dropna(subset=["experimentator"]).pivot_table(index="subject", columns="experimentator", values=col, aggfunc="mean")
            if ce.shape[1] == 2 and ce.notna().all(axis=None):
                a_, b_ = sorted(ce.columns)
                rows += rm_rows("RM-ANOVA Experimenter", tk, oc, {f"{a_} − {b_}": ce[a_] - ce[b_]})
anv_g = pd.DataFrame(rows)
if not anv_g.empty:
    anv_g["p_holm"] = anv_g.groupby(["modell", "task", "outcome"])["p"].transform(lambda p: holm(p))   # Holm über die Effekte
    anv_g.round(4).to_csv(os.path.join(outdir, "stats_anova_grouped.csv"), index=False)


# ---------- Binomial test Task 1/2 ----------
rows = []
for (s, t), g in df[df.task.isin(tasks_main)].groupby(["subject", "task"]):
    for label, gg in [*([(f"Tag {x}", y) for x, y in g.groupby("tag")]), ("N = 6 days", g)]:
        v = gg["correct"].dropna()
        if len(v): rows.append(binom_row(int(v.sum()), len(v), proband=s, task=t, tag=label))
bt = pd.DataFrame(rows); bt["p_holm"] = bt.groupby("tag")["p"].transform(lambda p: holm(p))
bt.round(4).to_csv(os.path.join(outdir, "stats_binomial.csv"), index=False)

rows = []
for (s, t, c), g in df[df.task.isin(tasks_main)].groupby(["subject", "task", "cond"]):
    v = g["correct"].dropna()
    if len(v): rows.append(binom_row(int(v.sum()), len(v), proband=s, task=t, condition=c))
bc = pd.DataFrame(rows); bc["p_holm"] = holm(bc["p"])
bc.round(4).to_csv(os.path.join(outdir, "stats_binomial_conditions.csv"), index=False)

# ---------- print results ----------
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("Side Bias Task 1/2 (N = 6 days):")
print(sb[sb.tag == "alle Tage"][["proband", "task", "pct_" + LR_LABELS[1], "p", "p_holm", "bias_richtung", "d_prime", "criterion_c"]].round(3).to_string(index=False) if not sb.empty else "keine Daten")
if not anv_g.empty:
    print("\nMultifactorial ANOVA:")
    print(anv_g[["modell", "task", "outcome", "effekt", "n_probanden", "F", "p", "p_holm"]].round(3).to_string(index=False))
print("\nTask 3 – Side Bias (N = 6 days):")
print(seite[seite.tag == "alle Tage"].round(3).to_string(index=False) if not seite.empty else "keine Daten")
if not vgl.empty:
    print(f"\Comparison: {len(vgl)} Tests; (pooled over days) with p_perm < .05 (not corrected):")
    sig = vgl[(vgl.p_perm < .05) & (vgl.tag == "alle")]
    print(sig[["analyse", "outcome", "task", "proband", "vergleich", "mean_a", "mean_b", "p_perm", "p_holm"]].round(3).to_string(index=False) if len(sig) else "keine")
print(f"\nSaved to: {outdir}")