"""Generate the test-set confusion matrix from the saved project data and model."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def prepare_osha_rows():
    master = pd.read_csv(PROCESSED / "incidents_master.csv")
    cleaned = pd.read_csv(PROCESSED / "incidents_preprocessed.csv")
    data = master[
        ["incident_id", "source", "description", "og_relevance", "weak_category", "text_glitch"]
    ].merge(cleaned[["incident_id", "text_clean"]], on="incident_id")

    osha = data[data["source"] == "OSHA"].copy()
    osha = osha[osha["text_glitch"] == False]
    osha = osha[osha["text_clean"].str.strip() != ""]
    osha = osha.drop_duplicates(subset="text_clean")

    counts = osha["weak_category"].value_counts()
    rare_classes = counts[counts < 40].index.tolist()
    osha["category"] = osha["weak_category"]
    for rare_class in rare_classes:
        osha.loc[osha["category"] == rare_class, "category"] = "Other / Rare"
    osha.loc[osha["category"] == "Other", "category"] = "Other / Rare"
    return osha.reset_index(drop=True)


def main():
    osha = prepare_osha_rows()
    _, test_df = train_test_split(
        osha,
        test_size=0.15,
        stratify=osha["category"],
        random_state=42,
    )

    bundle = joblib.load(ROOT / "models" / "incident_classifier.joblib")
    predictions = bundle["model"].predict(test_df["text_clean"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        test_df["category"],
        predictions,
        ax=axes[0],
        cmap="Greys",
        xticks_rotation=40,
        colorbar=False,
    )
    axes[0].set_title("Counts")
    ConfusionMatrixDisplay.from_predictions(
        test_df["category"],
        predictions,
        ax=axes[1],
        normalize="true",
        cmap="Greys",
        xticks_rotation=40,
        colorbar=False,
        values_format=".2f",
    )
    axes[1].set_title("Share of each true class")
    plt.tight_layout()
    output = PROCESSED / "confusion_matrix_test.png"
    plt.savefig(output, dpi=200, bbox_inches="tight")
    print("Saved:", output)


if __name__ == "__main__":
    main()
