"""
Blockweise Randomisierung von Conditions mit Export nach ODS.

- 3 Blöcke, je 8 COMBINATIONS (Außer letzter Block da nur 2 COMBINATIONS), je 6 Wiederholungen pro COMBINATION (= 48 Trials in je Block 1 & 2, 12 in Block 3 )
- Innerhalb eines Blocks wird randomisiert & die Blöcke werden NICHT vermischt
- Jede Condition hat die von uns gewollten"Keys", die in der Tabelle
  jeweils eine eigene Spalte bekommen
"""

import random
import os
import pandas as pd
from odf.opendocument import OpenDocumentSpreadsheet
from odf.style import Style, ParagraphProperties, TextProperties, TableCellProperties
from odf.table import Table, TableRow, TableCell
from odf.text import P
from odf.table import Table, TableRow, TableCell, TableHeaderRows

# ----------------------------------------------------------------------
#  Settings
N_REPETITIONS = 6  # Wiederholungen pro Condition und Block
MAX_IN_A_ROW = 2  # max. gleiche Condition direkt hintereinander (None = egal)
SEED = None  # feste Zahl = reproduzierbar; None = jedes Mal anders

# Dateiname
PATH = "GP_crow/experiment_sheets"  # Ordner
FILE = "sheet_f.ods"  # Hier Dateinamen verändern!!
OUTPUT_FILE = os.path.join(PATH, FILE)

# Ausrichtung pro Spalte: "start" = links, "center" = mittig, "end" = rechts
# Spalten, die hier nicht stehen, bleiben im Standard
ALIGNMENT = {
    "Condition": "start",
    "Trial_in_block": "start",
    "Trial_total": "end",
    "Side": "center",
}

# Spalte, deren Zellen komplett umrandet werden
BORDER_COLUMN = "Check"
BORDER = "0.5pt solid #000000"

# ----------------------------------------------------------------------
#  Defining conditions
#    Jede Condition ist ein Dictionary. Die Keys sind frei wählbar und
#    werden später zu Spalten. Pro Block eine eigene Liste.
# ----------------------------------------------------------------------
BLOCKS = {
    "Task 1": [
        {
            "Condition": "C1",
            "Food": "Food",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C2",
            "Food": "Food",
            "Side": "1",
            "Bias": "Blind",
            "Check": None,
        },
        {
            "Condition": "C3",
            "Food": "Pretend",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C4",
            "Food": "Pretend",
            "Side": "1",
            "Bias": "Blind",
            "Check": None,
        },
        {
            "Condition": "C5",
            "Food": "Food",
            "Side": "2",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C6",
            "Food": "Food",
            "Side": "2",
            "Bias": "Blind",
            "Check": None,
        },
        {
            "Condition": "C7",
            "Food": "Pretend",
            "Side": "2",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C8",
            "Food": "Pretend",
            "Side": "2",
            "Bias": "Blind",
            "Check": None,
        },
    ],
    "Task 2": [
        {
            "Condition": "C9",
            "Food": "Food",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C10",
            "Food": "Food",
            "Side": "1",
            "Bias": "Blind",
            "Check": None,
        },
        {
            "Condition": "C11",
            "Food": "Pretend",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C12",
            "Food": "Pretend",
            "Side": "1",
            "Bias": "Blind",
            "Check": None,
        },
        {
            "Condition": "C13",
            "Food": "Food",
            "Side": "2",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C14",
            "Food": "Food",
            "Side": "2",
            "Bias": "Blind",
            "Check": None,
        },
        {
            "Condition": "C15",
            "Food": "Pretend",
            "Side": "2",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C16",
            "Food": "Pretend",
            "Side": "2",
            "Bias": "Blind",
            "Check": None,
        },
    ],
    "Task 3": [
        {
            "Condition": "C17",
            "Food": "Food",
            "Side": "1",
            "Bias": "Clever-Hans",
            "Check": None,
        },
        {
            "Condition": "C18",
            "Food": "Food",
            "Side": "1",
            "Bias": "Blind",
            "Check": None,
        },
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

    # randomize block/task order
    block_order = list(blocks.items())
    rng.shuffle(block_order)
    for i, (task_name, conditions) in enumerate(block_order):
        # Leere Zeile vor jedem Task außer dem ersten
        if i > 0:
            rows.append({})

        block_trials = randomize_block(conditions, n_reps, max_run, rng)
        for trial_in_block, trial in enumerate(block_trials, start=1):
            trial_total += 1
            row = {
                "Task": task_name,
                "Trial_in_block": trial_in_block,
                "Trial_total": trial_total,
            }
            row.update(trial)
            rows.append(row)
    df = pd.DataFrame(rows)

    # Spaltenreihenfolge (links -> rechts)
    cols = [
        "Condition",
        "Trial_in_block",
        "Trial_total",
        "Task",
        "Bias",
        "Food",
        "Side",
        "Check",
    ]
    df = df[cols]

    return df


# ----------------------------------------------------------------------
# 4) ODS-Export mit Formatierung
# ----------------------------------------------------------------------
def write_ods(df, path, file_name):
    doc = OpenDocumentSpreadsheet()

    # Zellstile anlegen: je Ausrichtung normal und fett (für die Kopfzeile)
    styles = {}
    for align in set(ALIGNMENT.values()):
        for bold in (False, True):
            name = f"{align}_{'b' if bold else 'n'}"
            st = Style(name=name, family="table-cell")
            st.addElement(ParagraphProperties(textalign=align))
            if bold:
                st.addElement(TextProperties(fontweight="bold"))
            doc.automaticstyles.addElement(st)
            styles[(align, bold)] = st

    bold_only = Style(name="bold_only", family="table-cell")
    bold_only.addElement(TextProperties(fontweight="bold"))
    doc.automaticstyles.addElement(bold_only)

    # Stile für die umrandete Spalte (normal und fett für die Kopfzeile)
    border_styles = {}
    for bold in (False, True):
        st = Style(name=f"border_{'b' if bold else 'n'}", family="table-cell")
        st.addElement(TableCellProperties(border=BORDER))
        if bold:
            st.addElement(TextProperties(fontweight="bold"))
        doc.automaticstyles.addElement(st)
        border_styles[bold] = st

    def make_cell(value, col=None, bold=False):
        if col == BORDER_COLUMN:
            style = border_styles[bold]
        elif col in ALIGNMENT:
            style = styles[(ALIGNMENT[col], bold)]
        elif bold:
            style = bold_only
        else:
            style = None
        kwargs = {"stylename": style} if style is not None else {}
        if value is None or pd.isna(value):
            return TableCell(**kwargs)
        if isinstance(value, (int, float)) or hasattr(value, "item"):
            return TableCell(valuetype="float", value=float(value), **kwargs)
        cell = TableCell(valuetype="string", **kwargs)
        cell.addElement(P(text=str(value)))
        return cell

    table = Table(name="Sheet1")

    # Kopfzeile (wird beim Drucken auf jeder Seite wiederholt)
    header = TableHeaderRows()
    tr = TableRow()
    for col in df.columns:
        tr.addElement(make_cell(col, col, bold=True))
    header.addElement(tr)
    table.addElement(header)

    # Datenzeilen
    for _, row in df.iterrows():
        tr = TableRow()
        if pd.isna(row["Condition"]):
            # Trennzeile zwischen den Tasks: komplett leer, ohne Rahmen
            for _col in df.columns:
                tr.addElement(TableCell())
        else:
            for col in df.columns:
                tr.addElement(make_cell(row[col], col))
        table.addElement(tr)

    # Dateiname ganz am Ende (eine Leerzeile Abstand)
    table.addElement(TableRow())
    tr = TableRow()
    tr.addElement(make_cell("File", bold=True))
    tr.addElement(make_cell(file_name))
    table.addElement(tr)

    doc.spreadsheet.addElement(table)
    doc.save(path)


# ----------------------------------------------------------------------
# 5) Execute
# ----------------------------------------------------------------------
if __name__ == "__main__":
    df = build_design(BLOCKS, N_REPETITIONS, MAX_IN_A_ROW, SEED)
    os.makedirs(PATH, exist_ok=True)
    write_ods(df, OUTPUT_FILE, FILE)

    print(df.head(10))
    print(f"\n{df['Condition'].notna().sum()} Trials gespeichert in '{OUTPUT_FILE}'")
    print("\nKontrolle (Anzahl pro Block und Condition):")
    print(df.groupby(["Task", "Condition"]).size())
