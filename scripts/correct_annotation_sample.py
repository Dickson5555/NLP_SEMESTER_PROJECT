"""Correct annotation column names and category labels in the 142-row sample."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANNOTATION = ROOT / "data" / "processed" / "annotation_sample.csv"

CATEGORY_MAP = {
    "Toxic/Asphyxiation": "Other / Rare",
    "Toxic / Asphyxiation": "Other / Rare",
    "Other": "Other / Rare",
}

CATEGORIES = [
    "Caught/Crushed",
    "Electrocution",
    "Fall",
    "Fire/Explosion",
    "Other / Rare",
    "Struck-by Object",
    "Vehicle/Transport",
]


def main():
    table = pd.read_csv(ANNOTATION).fillna("")

    table["category_annotator1"] = (
        table["category_annotator1"]
        .astype(str)
        .str.strip()
        .replace(CATEGORY_MAP)
    )

    factor_column = table["category_annotator2"].astype(str).str.strip()
    factor_map = {
        "Hazardous Energy / Release": "Hazardous Energy / Release",
        "Equipment / Mechanical Failure": "Equipment / Mechanical Failure",
        "Environmental / Weather": "Environmental / Weather",
    }
    proposed_factors = factor_column.replace(factor_map)
    proposed_factors = proposed_factors.replace({"Not stated": ""})

    if "contributing_factor" not in table.columns:
        table["contributing_factor"] = ""
    existing_notes = table["contributing_factor"].astype(str).str.strip()
    table["contributing_factor"] = existing_notes.mask(
        existing_notes == "", proposed_factors
    )

    table["category_annotator2"] = ""

    invalid = sorted(set(table["category_annotator1"]) - set(CATEGORIES))
    if invalid:
        raise ValueError("Unknown categories remain: " + ", ".join(invalid))

    backup = ANNOTATION.with_suffix(".csv.before_annotation_correction")
    if not backup.exists():
        pd.read_csv(ANNOTATION).to_csv(backup, index=False)

    table.to_csv(ANNOTATION, index=False)

    print("Corrected:", ANNOTATION)
    print("Backup:", backup)
    print("Category counts:")
    print(table["category_annotator1"].value_counts().to_string())
    print("Second annotator rows:", (table["category_annotator2"] != "").sum())
    print("Contributing factors filled:", (table["contributing_factor"] != "").sum())


if __name__ == "__main__":
    main()
