import sys
from pathlib import Path
import matplotlib.pyplot as plt

import functions_fin as fn
import config as cfg     

# ---------- Schriftgrößen ----------
plt.rcParams.update(
    {
        "font.size": 16,  # Allgemeine Schriftgröße
        "axes.titlesize": 16,  # Titel der Achsen
        "axes.labelsize": 16,  # X- und Y-Achsenbeschriftung
        "xtick.labelsize": 16,  # X-Achsen-Tick-Labels
        "ytick.labelsize": 16,  # Y-Achsen-Tick-Labels
        "legend.fontsize": 16,  # Legendentext
        "legend.title_fontsize": 16,  # Legendentitel
        "figure.titlesize": 16,  # Übergeordneter Figure-Titel (suptitle)
        "figure.figsize": (10, 6),
        "figure.titleweight": 'bold',
        # "figure.linesize": 5,
        # "figure.markersize": 12,
        "axes.linewidth": 3,
        "legend.loc": "lower center",
        "font.weight": "bold",
        # "legend.fontweight": "bold",
        "axes.labelweight": "bold",
        "xtick.major.size":    2,
        "ytick.major.size":    2,
        "axes.titleweight": "bold",
    }
)


# ---------- settings ----------
BASE = Path(__file__).resolve().parent.parent
FOLDER = sys.argv[1] if len(sys.argv) > 1 else str(BASE / "data")
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else str(BASE / "Protokoll_V2")
EXCLUDE_PREFIX = "pre_"          
EXCLUDE_ZERO_TIME = False        
TASK_LR = "Task 3"               
LR_LABELS = {1: "left", 2: "right"}  


COLS = {
    "Food": "#293465",              
    "Pretend": "#D98A33",          
    "Kontur_Food": "#7393b3",      
    "Kontur_Pretend": "#000000",   
    "Task 1": "#7393b3", "Task 2": "#D98A33", "Task 3": "#293465",
    "links": "#7393b3", "rechts": "#D98A33",
    "Probanden": ["#293465", "#D98A33", "#587DA2", "#CDB9A5"],   
    "Experimentatoren": [ "#293465", "#D98A33", "#587DA2", "#CDB9A5"],   
    "Tage": ["#587DA2", "#D98A33", "#CDB9A5"], "alle Tage": "#293465",
    "Mittel": "#000000",           
    "Schwarz": "#000000",          
    "Grau": "#808080",             
    "Schattierung": "#ebebeb",     
}


PER_ROW = 3                      
SHOW = False                     

# ---------- load data ----------
st = fn.load_data(FOLDER, OUTDIR, exclude_prefix=EXCLUDE_PREFIX, exclude_zero_time=EXCLUDE_ZERO_TIME,
                  task_lr=TASK_LR, lr_labels=LR_LABELS, colors=COLS, per_row=PER_ROW,
                  proband_map=cfg.PROBANDEN, exp_map=cfg.EXPERIMENTATOREN, bias_labels=cfg.BIAS_LABELS)

# ---------- Plots  ----------
figs = []
figs += fn.plot_correct_per_day(st)               
figs += fn.plot_task3_side(st)                    
[(name, fig)] = fn.plot_food_pretend_correct_time(st)
fig.set_size_inches(35, 15)
figs.append((name, fig))
figs += fn.plot_correct_all_days(st, sem=True)              
figs += fn.plot_correct_experimenter(st, sem=True)
figs += fn.plot_correct_vs_time(st)               
fn.save_all(st, figs, show=SHOW, fmt="pdf")

# ---------- print tables ----------
print(fn.write_tables(st))