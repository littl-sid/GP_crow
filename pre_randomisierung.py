"""
Blockweise Randomisierung von Conditions mit Export nach Excel.

- 2 Blöcke, je 4 Conditions, je 6 Wiederholungen pro Condition (= 24 Trials pro Block)
- Innerhalb eines Blocks wird randomisiert & die Blöcke werden NICHT vermischt
- Jede Condition hat die von uns gewollten"Keys", die in Excel
  jeweils eine eigene Spalte bekommen
"""

import random
import pandas as pd

# ----------------------------------------------------------------------
#  Settings

N_REPETITIONS = 6  # Wiederholungen pro Condition und Block
MAX_IN_A_ROW = 2  # max. gleiche Condition direkt hintereinander (None = egal)
SEED = None  # feste Zahl = reproduzierbar; None = jedes Mal anders

# Dateiname
OUTPUT_FILE = "GP_crow/pre_2.xlsx"  # Hier Dateinamen verändern!!

# ----------------------------------------------------------------------
#  Defining conditions
#    Jede Condition ist ein Dictionary. Die Keys sind frei wählbar und
#    werden später zu Excel-Spalten. Pro Block eine eigene Liste.
# ----------------------------------------------------------------------
BLOCKS = {
    "Task 1": [
        {
            "Condition": "C1",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Answer": None,
            "Time": None,
        },
        {"Condition": "C2", "Side": "1", "Bias": "Blind", "Answer": None, "Time": None},
        {
            "Condition": "C3",
            "Side": "2",
            "Bias": "Clever-Hans",
            "Answer": None,
            "Time": None,
        },
        {"Condition": "C4", "Side": "2", "Bias": "Blind", "Answer": None, "Time": None},
    ],
    "Task 2": [
        {
            "Condition": "C5",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Answer": None,
            "Time": None,
        },
        {"Condition": "C6", "Side": "1", "Bias": "Blind", "Answer": None, "Time": None},
        {
            "Condition": "C7",
            "Side": "2",
            "Bias": "Clever-Hans",
            "Answer": None,
            "Time": None,
        },
        {"Condition": "C8", "Side": "2", "Bias": "Blind", "Answer": None, "Time": None},
    ],
}


# ----------------------------------------------------------------------
# 3) Randomizing
# ----------------------------------------------------------------------
def has_too_many_in_a_row(sequence, max_run):
    """Prüft, ob dieselbe Condition öfter als max_run direkt hintereinander kommt."""
    run = 1
    for prev, cur in zip(sequence, sequence[1:]):
        run = run + 1 if cur["Condition"] == prev["Condition"] else 1
        if run > max_run:
            return True
    return False


def randomize_block(conditions, n_reps, max_run, rng):
    """Liefert eine zufällig gemischte Trial-Liste für einen Block."""
    trials = conditions * n_reps  # jede Condition n_reps-mal
    while True:
        rng.shuffle(trials)
        if max_run is None or not has_too_many_in_a_row(trials, max_run):
            return list(trials)


def build_design(blocks, n_reps, max_run, seed):
    rng = random.Random(seed)
    rows = []
    trial_total = 0

    # ranodmize nlock/task order
    block_order = list(blocks.items())
    rng.shuffle(block_order)
    for task_name, conditions in block_order:
        # for task_name, conditions in blocks.items():  # Blöcke bleiben getrennt
        block_trials = randomize_block(conditions, n_reps, max_run, rng)
        for trial_in_block, trial in enumerate(block_trials, start=1):
            trial_total += 1
            row = {
                "Task": task_name,
                "Trial_in_block": trial_in_block,
                "Trial_total": trial_total,
            }
            row.update(trial)  # alle Keys -> eigene Spalten
            rows.append(row)
    df = pd.DataFrame(rows)

    # Condition als erste Spalte setzen
    cols = ["Condition"] + [col for col in df.columns if col != "Condition"]
    df = df[cols]

    return df


# ----------------------------------------------------------------------
# 4) Execute + EXCEL-Export
# ----------------------------------------------------------------------
if __name__ == "__main__":
    df = build_design(BLOCKS, N_REPETITIONS, MAX_IN_A_ROW, SEED)
    df.to_excel(OUTPUT_FILE, index=False)

    print(df.head(10))
    print(f"\n{len(df)} Trials gespeichert in '{OUTPUT_FILE}'")
    print("\nKontrolle (Anzahl pro Block und Condition):")
    print(df.groupby(["Task", "Condition"]).size())
