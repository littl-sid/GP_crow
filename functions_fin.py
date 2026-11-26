import sys, re, glob, os, io
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------- replaced in main.py ----------
DEFAULT_COLS = {
    "Food": "#1b2452",             
    "Pretend": "#bfcd63",          
    "Kontur_Food": "#7393b3",      
    "Kontur_Pretend": "#000000",   
    "Task 1": "#7393b3", "Task 2": "#bfcd63", "Task 3": "#1b2452",
    "links": "#7393b3", "rechts": "#bfcd63",
    "Probanden": ["#1b2452", "#bfcd63", "#7393b3", "#b2bec0"],      
    "Experimentatoren": [ "#293465", "#D98A33", "#587DA2", "#CDB9A5"],
    "Tage": ["#7393b3", "#bfcd63", "#b2bec0"], "alle Tage": "#1b2452",
    "Mittel": "#000000",          
    "Food_correct": "#293465", "Food_time": "#587DA2",          
    "Pretend_correct": "#D98A33", "Pretend_time": "#CDB9A5",    
    "Achse_links": "#293465", "Achse_rechts": "#587DA2",        
    "Schwarz": "#000000",          
    "Grau": "#808080",             
    "Schattierung": "#ebebeb",     
}

# settings (also replaced in main.py)
COLS = DEFAULT_COLS
INK, GREY, SHADE = DEFAULT_COLS["Schwarz"], DEFAULT_COLS["Grau"], DEFAULT_COLS["Schattierung"]   
LR_LABELS = {1: "links", 2: "rechts"}      
BIAS_LABELS = {"Clever-Hans": "Clever-Hans", "Blind": "Blind"}   
SHOW_FOOTNOTES = False                     
ANNOT_FS = 18                              
STAT_NOTE = ""        


def footnote(fig, text, **kw):
    """Erklärungstext links unten unter dem Plot (nur wenn SHOW_FOOTNOTES = True)."""
    if SHOW_FOOTNOTES:
        fig.text(0.01, -0.005, text, **kw)


def natkey(s):
    """Natürliche Sortierung (C2 vor C10, Task 1 vor Task 2)"""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


# =====================================================================================
# read in and clear data
# =====================================================================================
class Aliaser:
    def __init__(self, mapping, prefix):
        self.map, self.prefix, self.auto = dict(mapping or {}), prefix, {}

    def __call__(self, name):
        if name in self.map: return str(self.map[name])
        if name not in self.auto:
            used = set(self.map.values()) | set(self.auto.values()); k = 1
            while f"{self.prefix} {k}" in used: k += 1
            self.auto[name] = f"{self.prefix} {k}"
            print(f"Hinweis: kein Pseudonym für '{name}' in config.py -> '{self.auto[name]}' "
                  "(bitte eintragen, damit die Zuordnung fest bleibt)")
        return self.auto[name]


def read_csv_robust(path):
    """CSV einlesen mit Kodierungs- und Trennzeichen-Erkennung (UTF-8, sonst Windows-1252/Latin-1; , ; oder Tab)."""
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    if enc != "utf-8-sig":
        print(f"Hinweis: {os.path.basename(path)} ist nicht UTF-8 – gelesen als {enc}")
    first = text.splitlines()[0] if text.strip() else ""
    sep = max([",", ";", "\t"], key=first.count)
    return pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")


def _normalize(series, table, name, stem):
    """Werte tolerant erkennen (Groß-/Kleinschreibung, Leerzeichen, - und _ egal); Unbekanntes wird gemeldet."""
    key = series.astype("string").str.lower().str.replace(r"[\s_\-]+", "", regex=True)
    out = key.map(table)
    unknown = series[series.notna() & out.isna()]
    if len(unknown):
        print(f"Warnung {stem}: Spalte '{name}' enthält unbekannte Werte {sorted(set(map(str, unknown)))[:5]} "
              f"(erwartet: {sorted(set(table.values()))})")
    return out.where(out.notna(), series)


def clean_file(d, stem, exp_alias=None, bias_labels=None):
    miss = [c for c in ["task", "trial_total", "side", "answer", "time_s", "bias", "food"] if c not in d.columns]
    if miss:
        sys.exit(f"{stem}: Spalten fehlen: {miss}. Gefunden: {list(d.columns)} (Trennzeichen/Kopfzeile prüfen)")
    d = d.dropna(subset=["task", "trial_total"]).copy()          # z. B. leere Zeile + "File sheet_c.ods"
    d["bias"] = _normalize(d["bias"], {"cleverhans": "Clever-Hans", "blind": "Blind"}, "bias", stem)
    d["food"] = _normalize(d["food"], {"food": "Food", "pretend": "Pretend"}, "food", stem)
    for c in ["trial_in_block", "trial_total", "side", "answer", "time_s"]:
        orig = d[c]
        if pd.api.types.is_numeric_dtype(orig):
            num = pd.to_numeric(orig, errors="coerce")
        else:                                                    
            t = orig.astype("string").str.strip()
            num = pd.to_numeric(t.str.replace(",", ".", regex=False), errors="coerce")
            if c in ("side", "answer"):
                tok = pd.to_numeric(t.str.lower().map({"l": 1, "links": 1, "left": 1, "r": 2, "rechts": 2, "right": 2}), errors="coerce")
                if tok.notna().any():
                    print(f"Hinweis {stem}: Spalte '{c}' enthält Text (L/R bzw. links/rechts) -> als 1 (links) / 2 (rechts) gelesen")
                    num = num.fillna(tok)
        bad = orig[orig.notna() & num.isna()]
        d[c] = num.astype(float)
        if len(bad):
            print(f"Warnung {stem}: Spalte '{c}' enthält nicht-numerische Werte {sorted(set(map(str, bad)))[:5]} -> als fehlend gelesen")
    persons = list(dict.fromkeys(d["person"].dropna().astype(str).str.strip())) if "person" in d.columns else []
    d = d.rename(columns={"experimenter": "experimentator"})
    if "experimentator" not in d.columns:
        if len(persons) >= 2:     
            d["experimentator"] = d["bias"].map({"Clever-Hans": persons[0], "Blind": persons[1]})
        else:
            print(f"Hinweis {stem}: weniger als 2 Personen in Spalte 'Person' -> kein Experimentator")
    if "experimentator" in d.columns and exp_alias is not None:      
        d["experimentator"] = d["experimentator"].map(
            lambda v: exp_alias(str(v).strip()) if pd.notna(v) and str(v).strip() else np.nan)
    d = d.drop(columns=["person"], errors="ignore")                  
    if bias_labels:                                                  
        d["bias"] = d["bias"].map(lambda v: bias_labels.get(v, v))
    return d


def _read_stats(outdir, name):
    pth = os.path.join(outdir, name)
    keys = ("analyse", "outcome", "task", "proband", "tag", "bedingung", "vergleich")
    return pd.read_csv(pth, dtype={c: str for c in keys}) if os.path.exists(pth) else None


def sig_label(p):
    """*** < .001, ** < .01, * < .05, else n.s."""
    return None if p is None or pd.isna(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


@dataclass
class Studie:
    df: pd.DataFrame
    outdir: str
    task_lr: str
    lr_labels: dict
    colors: dict
    per_row: int
    subjects: list
    tags: list
    tasks: list
    tasks_main: list          
    conds: list               
    cols: dict                
    has_exp: bool
    vgl: pd.DataFrame = None  
    seite: pd.DataFrame = None   
    sidebias: pd.DataFrame = None  
    seq: pd.DataFrame = None       
    cond_col: dict = field(default_factory=dict)    
    cond_edge: dict = field(default_factory=dict)   
    cond_hat: dict = field(default_factory=dict)    
    bias_ch: str = "Clever-Hans"                    
    bias_bl: str = "Blind"                          

    @property
    def has_stats(self):
        return self.vgl is not None


    @property
    def subj_handles(self):
        return [Patch(color=self.cols[s], label=s) for s in self.subjects]


    def task_color(self, t):
        if t in self.colors: return self.colors[t]
        cyc = self.colors["Probanden"]; return cyc[self.tasks.index(t) % len(cyc)]


    def bias_note(self):
        return (f"Farbe: Food/Pretend; schraffiert = {self.bias_bl}, einfarbig = {self.bias_ch}. "
                f"Klammern: {self.bias_ch} vs {self.bias_bl} innerhalb Food (Balken 1-2) bzw. Pretend (Balken 3-4); darüber Food vs Pretend "
                f"innerhalb {self.bias_ch} (Balken 1+3, Beschriftung \"{self.bias_ch}\") bzw. {self.bias_bl} (Balken 2+4, Beschriftung \"{self.bias_bl}\"). ")


    def explain_missing_stats(self, where):
        """Gibt aus, woran fehlende Signifikanz-Klammern liegen können."""
        ch, bl = self.bias_ch, self.bias_bl
        want = [f"{b}\n{f}" for b in (ch, bl) for f in ("Food", "Pretend")]
        print(f"Diagnose {where}:")
        print(f"  Conditions in den Daten : {[c.replace(chr(10), ' / ') for c in self.conds]}")
        print(f"  Conditions erwartet     : {[c.replace(chr(10), ' / ') for c in want]}")
        if self.vgl is None:
            print(f"  stats_vergleiche.csv fehlt in {self.outdir} (statistik.py mit demselben Ausgabeordner ausführen)"); return
        v = self.vgl
        print(f"  Probanden Plot / Tabelle: {self.subjects} / {sorted(v.proband.unique())}")
        print(f"  Tag-Ebenen in Tabelle   : {sorted(v.tag.unique())}")
        a = sorted(a_ for a_ in v.analyse.unique() if a_.startswith(('A ', 'B ')))
        print(f"  Analysen (A/B) in Tabelle: {a}")
        print(f"  erwartet u. a.          : ['A Bias | nur Food', 'A Bias | nur Pretend', 'B Food/Pretend | nur {ch}', 'B Food/Pretend | nur {bl}']")

    def day_title(self, t):
        return f"Day {t}"


    def stat_rows(self, analyse, outcome, task, proband, tag):
        if self.vgl is None: return None
        v = self.vgl
        return v[(v.analyse == analyse) & (v.outcome == outcome) & (v.task == str(task)) & (v.proband == str(proband)) & (v.tag == str(tag))]


    def stat_label(self, *args):
        r = self.stat_rows(*args)
        return None if r is None or r.empty else sig_label(r.iloc[0]["p_holm"])


    def cond_legend(self):
        return [Patch(facecolor=self.cond_col[c], hatch=self.cond_hat[c], edgecolor=self.cond_edge[c], linewidth=2,
                      label=c.replace("\n", " / ")) for c in self.conds]


def load_data(folder, outdir, exclude_prefix="pre_", exclude_zero_time=False, task_lr="Task 3",
              lr_labels=None, colors=None, per_row=3, proband_map=None, exp_map=None, bias_labels=None):
    lr_labels = lr_labels or LR_LABELS
    bias_labels = bias_labels or BIAS_LABELS
    global INK, GREY, SHADE
    colors = {**DEFAULT_COLS, **(colors or {})}                                  # fehlende Farben aus DEFAULT_COLS
    INK, GREY, SHADE = colors["Schwarz"], colors["Grau"], colors["Schattierung"]
    subj_alias, exp_alias = Aliaser(proband_map, "Proband"), Aliaser(exp_map, "Experimentator")
    ch, bl = bias_labels.get("Clever-Hans", "Clever-Hans"), bias_labels.get("Blind", "Blind")
    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if exclude_prefix:
        files = [f for f in files if not os.path.basename(f).startswith(exclude_prefix)]
    frames = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = re.match(r"^(.*)_(\d+)$", stem)
        if not m:
            print(f"Übersprungen (Format Name_Nr fehlt): {stem}"); continue
        d = read_csv_robust(f)
        d.columns = [c.strip().lower() for c in d.columns]
        d = clean_file(d, stem, exp_alias=exp_alias, bias_labels=bias_labels)
        d["subject"], d["tag"] = subj_alias(m.group(1)), int(m.group(2))
        frames.append(d)
    if not frames:
        sys.exit(f"Keine passenden CSV-Dateien in {folder}")
    df = pd.concat(frames, ignore_index=True).sort_values(["subject", "tag", "trial_total"]).reset_index(drop=True)

    # correct / false / 0
    df["category"] = np.where(df["side"] == 0, "0", np.where(df["side"].isna() | df["answer"].isna(), "fehlt",
                              np.where(df["side"] == df["answer"], "richtig", "falsch")))
    df["correct"] = (df["category"] == "richtig").astype(float)
    df.loc[df["category"] == "fehlt", "correct"] = np.nan        


    # check data
    _vals = lambda x: sorted({int(v) if float(v).is_integer() else float(v) for v in x.dropna()})
    print("Datencheck (pro Datei): Trials | Side-Werte | Answer-Werte | richtig/falsch/0/fehlt (Trials) | Time_s fehlt")
    for (s_, t_), g in df.groupby(["subject", "tag"]):
        c = g["category"].value_counts()
        print(f"  {s_}_{t_}: {len(g)} | Side {_vals(g.side)} | Answer {_vals(g.answer)} | "
              f"{c.get('richtig', 0)}/{c.get('falsch', 0)}/{c.get('0', 0)}/{c.get('fehlt', 0)} | {100 * g.time_s.isna().mean():.0f} %")
    if df["correct"].notna().sum() == 0 or (df["correct"].dropna() == 0).all():
        sys.exit("WARNUNG: Kein einziger Trial gilt als richtig/gültig – Kodierung von Side/Answer prüfen (müssen Zahlen 1/2 sein). Abbruch.")
    print()

    df["links"] = np.where(df["answer"].isin([1, 2]), (df["answer"] == 1).astype(float), np.nan)   # Antwort "links" (Seitenbias)

    if "trial_in_block" not in df:
        df["trial_in_block"] = df.groupby(["subject", "tag", "task"]).cumcount() + 1
    if exclude_zero_time:
        df.loc[df["time_s"] == 0, "time_s"] = np.nan

    # Experimenter 
    has_exp = "experimentator" in df.columns and df["experimentator"].notna().any()
    if has_exp:
        df["experimentator"] = (df.groupby(["subject", "tag"])["experimentator"]
                                  .transform(lambda x: x.ffill().bfill()).astype("string").str.strip())
    if has_exp and df["experimentator"].isna().any():
        miss = sorted({f"{r.subject}_{r.tag}" for r in df.loc[df["experimentator"].isna(), ["subject", "tag"]].itertuples()})
        print("Warnung: kein Experimentator für " + ", ".join(miss) +
              " – Spalte 'Person' prüfen (zwei Namen?) und ob Bias genau 'Clever-Hans' / 'Blind' lautet.")

    if has_exp and (df.groupby(["subject", "bias"])["experimentator"].nunique().max() == 1 and
                    df.groupby(["subject", "experimentator"])["bias"].nunique().max() == 1):
        print("Hinweis: Experimentator und Bias sind je Proband identisch aufgeteilt (konfundiert) – "
              "Experimentator-Vergleiche entsprechen dem Bias-Vergleich.")

    # Conditions = Bias x Food 
    df["cond"] = df["bias"] + "\n" + df["food"]
    order = [b + "\n" + f for f in ["Food", "Pretend"] for b in [ch, bl]]      
    conds = [c for c in order if c in set(df["cond"].dropna())] + sorted(set(df["cond"].dropna()) - set(order))

    subjects = sorted(df["subject"].unique(), key=natkey)
    tasks = sorted(df["task"].unique(), key=natkey)
    st = Studie(
        df=df, outdir=outdir, task_lr=task_lr, lr_labels=lr_labels, colors=colors, per_row=per_row,
        subjects=subjects, tags=sorted(df["tag"].unique()), tasks=tasks,
        tasks_main=[t for t in tasks if t != task_lr], conds=conds,
        cols={s_: colors["Probanden"][i % len(colors["Probanden"])] for i, s_ in enumerate(subjects)}, has_exp=has_exp,
        vgl=_read_stats(outdir, "stats_vergleiche.csv"), seite=_read_stats(outdir, "stats_task3_seite.csv"),
        sidebias=_read_stats(outdir, "stats_sidebias.csv"), seq=_read_stats(outdir, "stats_sequentiell.csv"),
        bias_ch=ch, bias_bl=bl)
    food = lambda c: c.split("\n")[-1]
    st.cond_col = {c: colors.get(food(c), "grey") for c in conds}                      
    st.cond_edge = {c: colors.get("Kontur_" + food(c), colors["Schwarz"]) for c in conds}   
    st.cond_hat = {c: ("//" if c.split("\n")[0] == bl else None) for c in conds}   
    if not st.has_stats:
        print("Hinweis: stats_vergleiche.csv nicht gefunden -> keine Signifikanz-Annotationen. Erst statistik.py ausführen.")
    return st


# =====================================================================================
# plot helüper funcs
# =====================================================================================
def panels(st, n, w=5.0, h=4.0, per_row=None):
    """n Panels in grid, shared y-axis"""
    ncol = min(n, per_row or st.per_row); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), sharey=True, squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]: ax.axis("off")
    return fig, flat[:n]


def grouped_bars(ax, table, groups, series, colors, ylabel, width=0.8, hatches=None, edges=None, yerr=None):
    ink = INK
    """table: DataFrame, Index = Groups (x), columns = series"""
    n = len(series); w = width / n; x = np.arange(len(groups))
    for i, s in enumerate(series):
        ye = None if yerr is None else yerr.reindex(groups)[s].values
        ax.bar(x + (i - (n - 1) / 2) * w, table.reindex(groups)[s].values, w, yerr=ye, capsize=2, ecolor=ink,
               color=colors[s], edgecolor=(edges or {}).get(s, ink), lw=2.0 if edges else .5, hatch=(hatches or {}).get(s))
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel(ylabel)


def bar_x(group_idx, series_idx, n_series, width=0.8):
    return group_idx + (series_idx - (n_series - 1) / 2) * (width / n_series)


def bracket(ax, x1, x2, y, h, text, color=None, fs=ANNOT_FS):
    color = color or INK
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=1.5, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=fs, color=color,
            fontweight="bold" if "*" in text else "normal")


def annotate_bias(st, ax, task, tag, ymax_data=100, step=8):
    if not st.has_stats: return False
    n = len(st.conds); ci = {c: k for k, c in enumerate(st.conds)}
    ch, bl = st.bias_ch, st.bias_bl
    CHF, CHP, BLF, BLP = (f"{ch}\nFood", f"{ch}\nPretend", f"{bl}\nFood", f"{bl}\nPretend")
    if not all(c in ci for c in (CHF, CHP, BLF, BLP)): return False
    drawn = False
    for si, sj in enumerate(st.subjects):
        xb = lambda c: bar_x(si, ci[c], n)
        specs = [("A Bias | nur Food", "Food", xb(CHF), xb(BLF), 0),
                 ("A Bias | nur Pretend", "Pretend", xb(CHP), xb(BLP), 1),
                 (f"B Food/Pretend | nur {ch}", ch, xb(CHF), xb(CHP), 2),     
                 (f"B Food/Pretend | nur {bl}", bl, xb(BLF), xb(BLP), 3)]
        for an, short, x1, x2, lev in specs:
            lab = st.stat_label(an, "correct", task, sj, tag if isinstance(tag, str) else f"Tag {tag}")
            if lab:
                bracket(ax, x1, x2, ymax_data + 2 + lev * step, 2.5, f"{short}: {lab}", fs=ANNOT_FS - .5); drawn = True
    if drawn:
        ax.set_ylim(0, ymax_data + 2 + 4 * step + 4); ax.set_yticks([0, 25, 50, 75, 100])
    return drawn


def save_all(st, figs, show=False, fmt="png", dpi=200):
    paths = []

    for name, fig in figs:
        base, _ = os.path.splitext(name)
        filename = f"{base}.{fmt}"
        path = os.path.join(st.outdir, filename)

        fig.savefig(
            path,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight"
        )
        paths.append(path)

    if show:
        plt.show()

    for _, fig in figs:
        plt.close(fig)

    print(f"{len(paths)} Plots gespeichert in: {st.outdir}")
    return paths



# =====================================================================================
# Plots 
# =====================================================================================
def plot_correct_per_day(st):
    """1) % correct (Task 1, 2): x = Crow, bars = Conditions (Bias x Food).
    Pro Task eine Figur mit 6 Subplots: 3 Reihen mit je 2 Plots (zwei Tage pro Reihe)."""
    out = []
    n_s = len(st.subjects)

    for t in st.tasks_main:
        drawn_any = False

        fig, axes = plt.subplots(
            3, 2,
            figsize=(2 * max(5.8, 1.5 * n_s + 1.5), 3 * 4.2),
            sharey=True,
            squeeze=False
        )

        for j, tag in enumerate(st.tags):
            ax = axes[j // 2, j % 2]
            d = st.df[(st.df.tag == tag) & (st.df.task == t)]

            pv = lambda f: (
                d.pivot_table(
                    index="subject",
                    columns="cond",
                    values="correct",
                    aggfunc=f
                )
                .reindex(index=st.subjects, columns=st.conds) * 100
            )

            grouped_bars(
                ax,
                pv("mean"),
                st.subjects,
                st.conds,
                st.cond_col,
                "% correct (mean ± SEM)",
                hatches=st.cond_hat,
                edges=st.cond_edge,
                yerr=pv("sem")
            )

            for row in range(3):
                for col in range(2):
                    if (row, col) != (1, 0):
                        axes[row, col].set_ylabel("")

            ax.axhline(50, color=INK, ls="--", lw=1.5)
            ax.set_ylim(0, 105)
            ax.spines[["right", "top"]].set_visible(False)

            drawn_any = annotate_bias(
                st, ax, t, tag, ymax_data=105
            ) or drawn_any

            ax.set_title(f"{st.day_title(tag)}")

        for k in range(len(st.tags), 6):
            axes[k // 2, k % 2].set_visible(False)

        legend = fig.legend(
            handles=st.cond_legend(),
            loc="lower center",
            bbox_to_anchor=(0.5, -0.05),
            frameon=True,
            title="Condition",
            ncol=4
        )
        legend.get_frame().set_linewidth(4)

        fig.tight_layout()

        if st.has_stats:
            footnote(
                fig,
                st.bias_note() + STAT_NOTE,
                fontsize=ANNOT_FS,
                va="top"
            )

            if not drawn_any:
                print(
                    f"Hinweis Plot 1 ({t}): keine passenden Tests gefunden "
                    "-> keine Klammern."
                )
                st.explain_missing_stats("Plot 1")

        out.append((
            f"1_correct_per_day_task_{t.replace(' ', '_')}.png",
            fig
        ))

    return out


def plot_task3_side(st):
    """1b) Task 3: Side bias, y = % Side 1."""
    CROW_COLS = {"Crow A": "#514071", "Crow B": "#B9ACD3", "Crow C": "#286B78", "Crow D": "#A5C8CD"}

    d3 = st.df[(st.df.task == st.task_lr) & st.df["links"].notna()]
    if d3.empty:
        return []

    tags = st.tags

    g = d3.groupby(["subject", "tag"])["links"]
    m = g.mean() * 100

    fig, ax = plt.subplots(
        figsize=(max(6.8, 1.3 * len(tags) + 3.0), 4.8)
    )

    ns = len(st.subjects)
    dx = lambda i: (i - (ns - 1) / 2) * 0.07

    for i, s in enumerate(st.subjects):
        if s not in m.index.get_level_values(0):
            continue

        y = m.loc[s]

        ax.plot(
            y.index,
            y.values,
            marker="o",
            color=CROW_COLS[s],
            label=s,
            markersize=7,
            linewidth=3,
        )
        
        if st.seite is not None:
            r = st.seite[st.seite.proband == s]

            if "bedingung" in r.columns:
                r = r[r.bedingung == "gesamt"]

            for t in tags:
                rr = r[r.tag == f"Tag {t}"]

                if rr.empty:
                    continue

                p_holm = rr.iloc[0]["p_holm"]

                if p_holm >= .05:
                    continue

                xx = t + dx(i)
                yy = m.loc[(s, t)]

                ax.text(
                    xx,
                    min(yy, 104), # min(yy + 2.5 + (i % 3) * 3.5, 104)
                    sig_label(p_holm),
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    color=CROW_COLS[s],
                    fontweight="bold"
                )

    ax.axhline(50, color=INK, ls="--", lw=3)

    ax.set_xticks(list(tags))
    ax.set_xticklabels([str(t) for t in tags])

    ax.set_xlim(min(tags) - 0.5, max(tags) + 0.5)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.set_xlabel("Day", fontweight="bold")
    ax.set_ylabel("% Side 1", fontweight="bold")
    ax.spines[["right", "top"]].set_visible(False)

    legend = ax.legend(
        frameon=True,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.5),
        ncol=4,
    )
    legend.get_frame().set_linewidth(4)

    fig.tight_layout()

    if st.seite is not None:
        footnote(
            fig,
            st.bias_note(),
            fontsize=ANNOT_FS,
            va="top"
        )

    return [("1-2_task3.png", fig)]


def plot_correct_all_days(st, sem=True):
    """3) % correct pooled across sessions, per Condition (Bias x Food)."""

    tasks = st.tasks_main
    n_s = len(st.subjects)

    fig, axes = plt.subplots(
        1, len(tasks),
        figsize=(max(11.0, 2.9 * n_s + 3.0), 5.2),
        sharey=True,
        sharex=False,
        squeeze=False,
    )
    axes = axes[0]

    for i, (ax, t) in enumerate(zip(axes, tasks)):
        d = st.df[st.df.task == t]

        pv = lambda f: (
            d.pivot_table(
                index="subject",
                columns="cond",
                values="correct",
                aggfunc=f,
            )
            .reindex(index=st.subjects, columns=st.conds)
            * 100
        )

        if i == 0:
         ylabel = "% correct (mean ± SEM)" if sem else "% correct"
        else:
         ylabel = ""

        grouped_bars(
            ax,
            pv("mean"),
            st.subjects,
            st.conds,
            st.cond_col,
            "% correct (mean ± SEM)" if sem else "% correct",
            hatches=st.cond_hat,
            edges=st.cond_edge,
            yerr=pv("sem") if sem else None,
        )

        if i != 0:
            ax.set_ylabel("")

        ax.axhline(50, color=INK, ls="--", lw=2)
        ax.set_ylim(0, 105)
        ax.spines[["right", "top"]].set_visible(False)

        drawn = annotate_bias(st, ax, t, "alle", ymax_data=105)
        if st.has_stats and not drawn:
            print(
                f"Hinweis Plot 3 ({t}): keine passenden Tests "
                f"(tag = 'alle') gefunden -> keine Klammern."
            )
            st.explain_missing_stats(f"Plot 3 ({t})")

        ax.set_title(t)

    leg = axes[-1].legend(
        handles=st.cond_legend(),
        loc="upper center",
        bbox_to_anchor=(-0.2, -0.16),
        ncol=len(st.conds),
        frameon=True,
        title="Condition",
    )
    leg.get_frame().set_linewidth(4)

    if st.has_stats:
        footnote(
            fig,
            st.bias_note() + STAT_NOTE,
            fontsize=ANNOT_FS,
            va="top",
        )

    return [("3_correct_total_2sub.png", fig)]



def _experimenter_fig(st, subsets, outcome, ylabel, what, scale, ref):
    """subsets: Liste (Titel, Teildaten, Tag-Ebene in stats_vergleiche.csv) – je Panel eines.
    x = Proband x Experimentator, Balken = Task 1 und Task 2, y = outcome; Klammern (Farbe = Task): Experimentator-Vergleich."""
    tasks_main = st.tasks_main
    task_col = {t: st.task_color(t) for t in tasks_main}
    pvs = []
    for title, d, stat_tag in subsets:        # Mittelwert und SEM zuerst berechnen (gemeinsame y-Achse)
        gl = [(s_, e) for s_ in st.subjects for e in sorted(d.loc[d.subject == s_, "experimentator"].dropna().unique())]
        labels = [f"{s_}\n{e}" for s_, e in gl]
        def pv(f):
            if not gl: return pd.DataFrame(columns=tasks_main)
            t_ = d.pivot_table(index=["subject", "experimentator"], columns="task", values=outcome, aggfunc=f) * scale
            t_ = t_.reindex(index=pd.MultiIndex.from_tuples(gl, names=["subject", "experimentator"]), columns=tasks_main)
            t_.index = labels
            return t_
        pvs.append((title, stat_tag, labels, pv("mean"), pv("sem")))
    if outcome == "correct": pvs = [(a_, b_, c_, m, se * 0) for a_, b_, c_, m, se in pvs]     # % correct: ohne SEM
    tops_all = [np.nanmax((m + se.fillna(0)).values) for _, _, _, m, se in pvs if len(m)]
    if not tops_all: return None
    gmax = np.nanmax(tops_all); step = gmax * 0.07; need = gmax * 1.05
    fig, axs = panels(st, len(pvs), w=max(5, 0.9 * max(len(p_[2]) for p_ in pvs)), h=4.4, per_row=2)
    for ax, (title, stat_tag, labels, tb, tb_se) in zip(axs, pvs):
        grouped_bars(ax, tb, labels, tasks_main, task_col, ylabel, yerr=None if outcome == "correct" else tb_se)
        if ref is not None: ax.axhline(ref, color=INK, ls="--", lw=.8)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([l.replace("\n", " / ") for l in labels], rotation=45, ha="right", rotation_mode="anchor")
        if st.has_stats and labels:
            tops = tb + tb_se.fillna(0)
            for sj in st.subjects:
                for ti, t in enumerate(tasks_main):
                    for _, row in st.stat_rows("C Experimentator | gepoolt", outcome, t, sj, stat_tag).iterrows():
                        na, nb = row["vergleich"].split(" − ")
                        ga, gb = f"{sj}\n{na}", f"{sj}\n{nb}"
                        if ga in labels and gb in labels:
                            v = tops.loc[[ga, gb]].values
                            y = (np.nanmax(v) if not np.all(np.isnan(v)) else 0) * 1.04 + ti * step
                            bracket(ax, bar_x(labels.index(ga), ti, len(tasks_main)), bar_x(labels.index(gb), ti, len(tasks_main)),
                                    y, step * 0.3, f"{t.replace('Task ', 'T')}: {sig_label(row['p_holm'])}")
                            need = max(need, y + step * 1.6)
    if st.has_stats:
        axs[0].set_ylim(0, need)                       # y-Achse ist geteilt -> gilt für alle Panels
        if scale == 100: axs[0].set_yticks([0, 25, 50, 75, 100])
    fig.legend(handles=[Patch(facecolor=task_col[t], edgecolor=INK, label=t) for t in tasks_main],
               loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    if st.has_stats:
        df = st.df
        conf = (df.groupby(["subject", "bias"])["experimentator"].nunique().max() == 1 and
                df.groupby(["subject", "experimentator"])["bias"].nunique().max() == 1)
        footnote(fig, f"Klammern: Experimentator-Vergleich ({what}) innerhalb des Tasks (T1 = Task 1, T2 = Task 2), je Proband. " + STAT_NOTE +
                 ("Achtung: Experimentator und Bias sind hier identisch aufgeteilt (konfundiert)." if conf else ""),
                 fontsize=ANNOT_FS, va="top")
    return fig


def plot_correct_experimenter(st, sem=True):
    """5 Experimenter vs. % correct per crow and task."""
    df = st.df[st.df["task"].isin(st.tasks_main) & st.df["correct"].notna() & st.df["experimentator"].notna()]
    if df.empty: return []
    pal = st.colors.get("Experimentator_Paar", ["#ffffff", "#b7bcbd"])             
    n_s, n_t = len(st.subjects), len(st.tasks_main)
    fig, ax = plt.subplots(figsize=(max(10, 1.3 * n_s * (n_t + 1) + 3), 5.5))
    ticks, tick_labels, n_e_max = [], [], 0
    for j, s_ in enumerate(st.subjects):
        ds = df[df["subject"] == s_]
        exps = sorted(ds["experimentator"].unique(), key=natkey)                   
        if not exps: continue
        n_e = len(exps); bar_w = 0.8 / n_e; n_e_max = max(n_e_max, n_e)
        for i, t in enumerate(st.tasks_main):
            d = ds[ds["task"] == t]
            if d.empty: continue
            g = d.groupby("experimentator")["correct"]
            means, sems = g.mean().reindex(exps) * 100, (g.sem() * 100).reindex(exps).fillna(0)
            xc = j * (n_t + 1) + i                                                
            for k, e in enumerate(exps):
                ax.bar(xc + (k - (n_e - 1) / 2) * bar_w, means[e], width=bar_w * 0.9, color=pal[k % len(pal)], edgecolor=INK,
                       linewidth=3, yerr=sems[e] if sem else None, capsize=3, ecolor=INK)
            if st.has_stats and not means.isna().all():                            
                for _, row in st.stat_rows("C Experimentator | gepoolt", "correct", t, s_, "alle").iterrows():
                    na, nb = row["vergleich"].split(" − ")
                    if na not in exps or nb not in exps: continue
                    xa, xb = (xc + (exps.index(n_) - (n_e - 1) / 2) * bar_w for n_ in (na, nb))
                    top = np.nanmax((means + (sems if sem else 0)).values)
                    bracket(ax, xa, xb, min(top + 4, 103), 2.5, sig_label(row["p_holm"]))
            ticks.append(xc); tick_labels.append(t)
        ax.text(j * (n_t + 1) + (n_t - 1) / 2, -0.12, s_, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontweight="bold", fontsize=19)                                    
        if j < n_s - 1: ax.axvline(j * (n_t + 1) + n_t, color=GREY, lw=2, ls=":")
    ax.set_xticks(ticks); ax.set_xticklabels(tick_labels)
    ax.set_xlim(-0.7, (n_s - 1) * (n_t + 1) + n_t - 0.3)
    ax.axhline(50, color=INK, ls="--", lw=3)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("% correct" + (" (mean ± SEM)" if sem else ""), fontweight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    
    ITE_DOMUM = {1: "I", 2: "II"}

    leg = ax.legend(handles=[Patch(facecolor=pal[k % len(pal)], edgecolor=INK, label=f"Experimenter {ITE_DOMUM[k + 1]}") for k in range(n_e_max)],
                    loc="lower center", bbox_to_anchor=(0.5, -0.4), frameon=True, ncol=n_e_max)
    leg.get_frame().set_linewidth(5)
    if st.has_stats:
        footnote(fig, "Permutationstest Experimentator-Vergleich, über alle Tage gepoolt, Holm-korrigiert: "
                 "*** p<.001, ** p<.01, * p<.05, n.s. = nicht signifikant.", fontsize=ANNOT_FS, va="top")
    return [("5_correct_experimenter.png", fig)]


def print_correct_summary(st):
    df = st.df

    summary = (
        df[df["task"].isin(st.tasks_main)]
        .groupby(["subject", "task", "food", "tag"], dropna=False)["correct"]
        .mean()
        .reset_index(name="pct_correct")
    )
    summary["pct_correct"] *= 100

    print("\n% correct: Tagesmittelwerte je Krähe, Task und Food-Bedingung")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    ranges = (
        summary
        .groupby(["subject", "task", "food"], dropna=False)["pct_correct"]
        .agg(["min", "max"])
        .reset_index()
    )
    ranges["range"] = (
        ranges["min"].astype(str) + "–" + ranges["max"].astype(str) + " %"
    )

    print("\nSpannweite der Tagesmittelwerte (% correct)")
    print(ranges.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    return summary, ranges


def plot_food_pretend_correct_time(st):
    """2b) learning curves und RT."""
    df = st.df

    summary, ranges = print_correct_summary(st)

    colors = {
        "Food": {
            "correct": "#293465",
            "time": "#587DA2",
        },
        "Pretend": {
            "correct": "#D98A33",
            "time": "#CDB9A5",
        },
    }

    AXIS_CORRECT = "#293465"
    AXIS_TIME = "#587DA2"

    tasks = st.tasks_main
    nrow = len(tasks)
    ncol = len(st.subjects)

    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(5.0 * ncol + 2.5, 4.0 * nrow),
        squeeze=False,
        gridspec_kw={"hspace": 0.25, "wspace": 0.25},
    )

    ax2_first = None

    for i, task in enumerate(tasks):
        for j, subject in enumerate(st.subjects):
            ax = axes[i, j]
            ax2 = ax.twinx()

            if i == 0 and j == 0:
                ax2_first = ax2

            d = df[
                (df.task == task)
                & (df.subject == subject)
            ]

            for food in ["Food", "Pretend"]:
                dd = d[d.food == food]

                if dd.empty:
                    continue

                g = dd.groupby("tag")

                correct = g["correct"].mean() * 100
                time = g["time_s"].median()

                ax.plot(
                    correct.index,
                    correct.values,
                    color=colors[food]["correct"],
                    lw=5,
                    marker="o" if food == "Food" else "s",
                    ls="-",
                    label=f"% correct [{food}]",
                    markersize=12,
                )

                ax2.plot(
                    time.index,
                    time.values,
                    color=colors[food]["time"],
                    lw=5,
                    marker="o" if food == "Food" else "s",
                    ls="--",
                    alpha=0.7,
                    label=f"Time (s) [{food}]",
                    markersize=12,
                )

            ax.axhline(
                50,
                color=st.colors["Grau"],
                ls=":",
                lw=5,
            )

            ax.set_ylim(0, 105)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks(list(st.tags))

            # Titel nur in der obersten Reihe
            if i == 0:
                ax.set_title(
                    subject,
                    fontsize=30,               #plt.rcParams["axes.titlesize"] - 3,
                )

            ax.spines["left"].set_color(AXIS_CORRECT)
            ax.tick_params(axis="y", colors=AXIS_CORRECT)

            ax2.spines["right"].set_color(AXIS_TIME)
            ax2.tick_params(axis="y", colors=AXIS_TIME)

            YLABEL_PAD = 18

            if j == 0:
                ax.set_ylabel(
                    "% correct",
                    fontweight="bold",
                    color=AXIS_CORRECT,
                    fontsize=26,
                    # labelpad=YLABEL_PAD,
                )

            if j == ncol - 1:
                ax2.set_ylabel(
                    "Time (s)",
                    fontweight="bold",
                    color=AXIS_TIME,
                    fontsize=26,
                    labelpad=YLABEL_PAD,
                )

            ax.tick_params(axis="y", labelleft=(j == 0))
            ax2.tick_params(axis="y", labelright=(j == ncol - 1))

            ax.set_xlabel("Day", fontweight="bold", fontsize=26)
   
    for i, task in enumerate(tasks):
        fig.text(
            0.08,
            (nrow - i - 0.5) / nrow,
            f"Task {i + 1}",
            rotation=90,
            va="center",
            ha="center",
            fontsize=30,
            fontweight="bold",
        )

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = ax2_first.get_legend_handles_labels()

    legend = fig.legend(
        h1 + h2,
        l1 + l2,
        frameon=True,
        fontsize=28,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        title="Condition",
        ncols=4,
    )
    legend.get_frame().set_linewidth(6)

    fig.tight_layout(rect=[0.06, 0.01, 1, 1])

    return [("2_learningcurve_time_correct.png", fig)]


def plot_correct_vs_time(st, n_bins=4):
    """7) % correct vs. RT."""

    df = st.df

    food_conditions = ["Food", "Pretend"]

    fig, axs = plt.subplots(
        len(food_conditions),
        len(st.tasks_main),
        figsize=(5.6 * len(st.tasks_main), 2 * 4.8),
        sharey=True,
        squeeze=False
    )

    for row, food in enumerate(food_conditions):
        for col, t in enumerate(st.tasks_main):
            ax = axs[row, col]

            for s in st.subjects:
                d = df[
                    (df.task == t)
                    & (df.subject == s)
                    & (df.food == food)
                    & df["correct"].notna()
                    & df["time_s"].notna()
                ].copy()

                if len(d) < 2 * n_bins:
                    continue

                bin_edges = np.geomspace(
                    max(df["time_s"].min(), 0.05),
                    df["time_s"].max(), 8)

                d["time_bin"] = pd.cut(
                    d["time_s"],
                    bins=bin_edges,
                    include_lowest=True,
                    ordered=True
                )

                g = d.groupby("time_bin", observed=True)
                x = g["time_s"].mean()
                y = g["correct"].mean() * 100

                ax.plot(
                    x,
                    y,
                    marker="o",
                    color=st.cols[s],
                    label=s
                )

            ax.axhline(50, color=GREY, ls="--", lw=1.5)
            ax.set_ylim(0, 105)

            if row == 0:
                ax.set_title(f"{t}")

            if row == len(food_conditions) - 1:
                ax.set_xlabel("logTime (s)")

            if col == 0:
                ax.set_ylabel(f"% correct ({food})")

    # Eine gemeinsame Legende für alle Subplots
    handles, labels = axs[0, 0].get_legend_handles_labels()

    # fig.legend(
    #     handles,
    #     labels,
    #     frameon=False,
    #     title="Proband",
    #     loc="center left",
    #     bbox_to_anchor=(1.02, 0.5)
    # )

    legend = ax.legend(handles, labels,
            frameon=True,
            loc="lower center",
            bbox_to_anchor=(0.4, -0.5),
            ncol=4,
        )
    legend.get_frame().set_linewidth(4)
    
    # fig.tight_layout()

    footnote(
        fig,
        f"Trials je Proband, Task und Food-Bedingung nach Dauer in {n_bins} "
        "gleich große Gruppen (Quartile) geteilt; alle Tage gepoolt.",
        fontsize=ANNOT_FS,
        va="top"
    )

    return [("7_correct_vs_time.png", fig)]


# =====================================================================================
# tables
# =====================================================================================
def write_tables(st):
    df = st.df
    summary = (df.groupby(["tag", "subject", "task"])
                 .agg(n=("correct", "size"), pct_richtig=("correct", lambda x: 100 * x.mean()),
                      pct_falsch=("category", lambda x: 100 * (x == "falsch").mean()),
                      pct_0=("category", lambda x: 100 * (x == "0").mean()),
                      zeit_mittel_s=("time_s", "mean")).round(2))
    summary.to_csv(os.path.join(st.outdir, "zusammenfassung.csv"))
    df.to_csv(os.path.join(st.outdir, "daten_mit_correct.csv"), index=False)
    return summary