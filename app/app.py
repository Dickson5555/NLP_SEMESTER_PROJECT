"""Streamlit interface for the UMaT oil and gas incident-analysis prototype."""
import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))            # so we can import our own modules

from file_loader import read_any_file, get_bytes_and_name, read_pdf_text
from bsee_parser import is_bsee_report, parse_bsee_report
from extraction import analyze_incident, oil_gas_relevance
from classifier import IncidentClassifier

GREEN = "#146B56"
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(
    page_title="Oil and gas incident analyzer | UMaT",
    page_icon=":material/analytics:",
    layout="wide",
)

st.title("Oil and gas safety incident analyzer", icon=":material/analytics:")
st.caption(
    "A UMaT NLP semester-project prototype for classifying incidents and surfacing "
    "reported contributing factors."
)
st.info(
    "Decision support only: model predictions and text-inferred factors require "
    "review by a qualified safety professional."
)

# loading
@st.cache_resource
def load_classifier():
    """Load the trained model once (cached between clicks)."""
    return IncidentClassifier(ROOT / "models" / "incident_classifier.joblib")


model_file = ROOT / "models" / "incident_classifier.joblib"
if not model_file.exists():
    st.error(
        "The trained model was not found. Run the notebooks in the order listed "
        "in README.md; model_training.ipynb exports this file."
    )
    st.stop()
classifier = load_classifier()


# sidebar
with st.sidebar:
    logo = ROOT / "app" / "assets" / "umat_logo.png"
    if logo.exists():
        st.image(str(logo), width=140, alt="University of Mines and Technology crest")
    st.markdown("### University of Mines and Technology, Tarkwa")
    st.caption("Faculty of Computing and Mathematical Sciences")
    st.markdown("**Semester project**  \nNLP-based classification and root cause analysis of oil & gas safety incidents")
    st.markdown("**Students**  \nAntiri Dickson (FCM.41.023.025.24)  \nSaaka Najilawu (FCM.41.023.080.24)")
    st.markdown("**Supervisor**  \nMiss Audery Asante")
    st.divider()
    threshold = st.slider("Human-review threshold", 0.30, 0.90, float(classifier.review_threshold), 0.05,
                          help="Predictions with a confidence below this value are flagged 'Requires Review'.")
    st.caption(f"Model: {classifier.model_name} (trained on {classifier.trained_on_rows} incident descriptions)")


#  helper functions
EXAMPLES = {
    "Electrocution on a well service rig": "Worker electrocuted when boom of oil well service rig contacted powerline.",
    "Fall from a derrick": "Worker killed in fall from oil derrick platform.",
    "Tank explosion": "Two workers killed in explosion of tanker containing petroleum waste.",
    "H2S exposure (toxic gas)": "Worker died from hydrogen sulfide exposure while gauging an oil tank.",
    "Longer narrative with causes": ("A pump failed due to corrosion of the discharge pipe and hydrocarbon gas was released. "
                                      "The operator did not follow the isolation procedure and the gas ignited, causing a flash fire."),
}


def show_status(status):
    """Green box for a normal prediction, orange box when the model is unsure."""
    if status.startswith("Requires Review"):
        st.warning("**Requires Review** - the model is not confident. Please check this incident manually.")
    else:
        st.success("**Model prediction** - confidence is above the review threshold.")


def show_analysis(analysis):
    """Show equipment, cause phrases and factor groups (shared by all result types)."""
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Equipment mentioned")
        if analysis["equipment"]:
            st.write(", ".join(analysis["equipment"]))
        else:
            st.caption("No equipment found in the text.")
        st.markdown("##### Cause phrases")
        if analysis["cause_phrases"]:
            phrases = pd.DataFrame(analysis["cause_phrases"], columns=["Trigger", "Phrase"]).drop_duplicates()
            st.dataframe(
                phrases,
                hide_index=True,
                alt="Cause-language triggers and phrases found in the incident report",
            )
        else:
            st.caption("No explicit cause language found (typical for one-line OSHA descriptions).")
    with col2:
        st.markdown("##### Contributing factor groups")
        if analysis["factors"]:
            factors = pd.DataFrame(analysis["factors"])
            factors.columns = ["Factor group", "Status", "Keyword"]
            st.dataframe(
                factors,
                hide_index=True,
                alt="Detected contributing-factor groups with their evidence status",
            )
            st.caption("*Explicitly Reported*: stated in the report's own cause section.  "
                       "*Text-Inferred*: found only in the description, so a person must confirm it.")
        else:
            st.caption("No factor group detected.")


def analyse_single_input(text, file_name=None, file_bytes=None):
    """Run the whole analysis for one incident and return a dictionary for display."""
    if file_bytes is not None and is_bsee_report(text):
        parsed = parse_bsee_report(file_bytes)
        sections = parsed["sections"]
        explicit = sections["probable_cause"] + " " + sections["contributing_cause"]
        return {
            "kind": "bsee",
            "parsed": parsed,
            "analysis": analyze_incident(sections["findings"], explicit),
            "prediction": classifier.predict(sections["findings"], threshold),
        }
    return {
        "kind": "text",
        "text": text,
        "prediction": classifier.predict(text, threshold),
        "analysis": analyze_incident(text),
        "oil_gas": oil_gas_relevance(text),
    }


def render_text_result(result):
    prediction = result["prediction"]
    left, middle, right = st.columns([2, 1, 2])
    left.metric("Predicted category", prediction["category"])
    middle.metric("Confidence", f"{prediction['confidence'] * 100:.0f}%")
    right.metric("Oil & gas keyword check", result["oil_gas"].capitalize())
    st.progress(min(1.0, prediction["confidence"]))
    show_status(prediction["status"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Most likely categories")
        top = pd.DataFrame(prediction["top_3"], columns=["Category", "Probability"])
        figure = px.bar(top.iloc[::-1], x="Probability", y="Category", orientation="h",
                        range_x=[0, 1], color_discrete_sequence=[GREEN])
        figure.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(
            figure,
            alt="Three highest predicted incident categories and their probabilities",
        )
    with c2:
        st.markdown("##### Why? Words that supported this category")
        if prediction["supporting_words"]:
            words = pd.DataFrame(prediction["supporting_words"], columns=["Word (cleaned)", "Strength"])
            st.dataframe(
                words,
                hide_index=True,
                alt="Words in the description that supported the selected category",
            )
        else:
            st.caption("No single word stands out.")
    st.divider()
    show_analysis(result["analysis"])


def render_bsee_result(result):
    parsed = result["parsed"]
    meta = parsed["meta"]
    sections = parsed["sections"]
    checked = parsed["checked"]

    st.success("Report type detected: **BSEE accident investigation report (Form 2010)**")
    st.info("For this report type the category comes from the report's **own check-boxes**. The text classifier was "
            "trained on short OSHA sentences, so it is not used as the main result here (see the note below).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Date", meta["date"])
    m2.metric("Operator", meta["operator"])
    m3.metric("Lease", meta["lease"])
    m4.metric("Area / Block", f"{meta['area']} {meta['block']}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Incident category (from form)", ", ".join(parsed["form_categories"]) or "Not ticked")
    c2.metric("Injury boxes ticked", ", ".join(checked.get("injury", [])) or "None")
    c3.metric("Cause box ticked", ", ".join(checked.get("cause_box", [])) or "None")

    st.markdown("##### Cause sections written by the investigator")
    st.markdown("**Probable cause:** " + (sections["probable_cause"] or "-"))
    st.markdown("**Contributing cause:** " + (sections["contributing_cause"] or "-"))
    if sections["recommendations"]:
        st.markdown("**Recommendations:** " + sections["recommendations"])
    with st.expander("Investigation findings (narrative)"):
        st.write(sections["findings"])

    st.divider()
    show_analysis(result["analysis"])
    with st.expander("Text classifier output (for information only)"):
        prediction = result["prediction"]
        st.write(f"Category: **{prediction['category']}**, confidence {prediction['confidence'] * 100:.0f}%")
        st.caption("The classifier learned from one-sentence OSHA descriptions. On a long BSEE narrative it is often "
                   "unsure and its label set has no 'crane / lifting' class, so treat this output with caution.")


# tabs
tab1, tab2, tab3, tab4 = st.tabs(
    ["Analyze one", "Analyze a dataset", "Model evaluation", "Project notes"]
)

# TAB 1
with tab1:
    st.subheader("Analyze one incident")
    mode = st.segmented_control(
        "Input type",
        ["Paste text", "Upload a report (PDF or TXT)"],
        default="Paste text",
    )

    text_to_analyse = ""
    file_name = None
    file_bytes = None
    warning = ""

    if mode == "Paste text":
        example_name = st.selectbox("Load an example (optional)", ["-"] + list(EXAMPLES.keys()))
        default_text = EXAMPLES.get(example_name, "")
        text_to_analyse = st.text_area("Incident description", value=default_text, height=150,
                                       key="text_" + example_name,
                                       placeholder="Paste an incident description here...")
    else:
        uploaded = st.file_uploader("Upload one incident report", type=["pdf", "txt"], key="single_upload")
        if uploaded is not None:
            file_bytes, file_name = get_bytes_and_name(uploaded)
            if file_name.lower().endswith(".pdf"):
                text_to_analyse, warning = read_pdf_text(file_bytes)
            else:
                text_to_analyse = file_bytes.decode("utf-8", errors="ignore")
            if warning:
                st.warning(warning)

    if st.button("Analyze incident", type="primary"):
        if len(text_to_analyse.strip()) < 10:
            st.warning("Please enter or upload some incident text first.")
        else:
            try:
                with st.spinner("Analysing..."):
                    use_bytes = file_bytes if (file_name and file_name.lower().endswith(".pdf")) else None
                    st.session_state["single_result"] = analyse_single_input(
                        text_to_analyse, file_name, use_bytes
                    )
            except LookupError as error:
                st.error(str(error))

    if "single_result" in st.session_state:
        st.divider()
        if st.session_state["single_result"]["kind"] == "bsee":
            render_bsee_result(st.session_state["single_result"])
        else:
            render_text_result(st.session_state["single_result"])

# TAB 2
with tab2:
    st.subheader("Analyze a dataset")
    st.caption("Upload CSV, Excel or PDF files. The text column is found automatically.")
    st.caption("Note: the OSHA FY15/FY16 sample files are the data the model was trained on, so they will look "
               "better than new data would. For a BSEE accident report use the *Analyze one* tab, "
               "which reads the report's own check-boxes.")
    uploads = st.file_uploader("Upload files", type=["csv", "xlsx", "xls", "pdf"],
                               accept_multiple_files=True, key="batch_upload")
    fast_mode = st.checkbox("Fast mode (classification only, skip equipment and factor extraction)", value=False)

    if uploads:
        tables = []
        for upload in uploads:
            try:
                table, file_warning = read_any_file(upload)
            except Exception as error:
                st.error(f"Could not read {upload.name}: {error}")
                continue
            if file_warning:
                st.warning(f"{upload.name}: {file_warning}")
            # a single BSEE form: use its investigation findings as the text
            if len(table) == 1 and is_bsee_report(table.loc[0, "text"]):
                data_bytes, _ = get_bytes_and_name(upload)
                table.loc[0, "text"] = parse_bsee_report(data_bytes)["sections"]["findings"]
                table["file_type"] = "BSEE form"
            tables.append(table)

        if tables:
            batch = pd.concat(tables, ignore_index=True)
            batch = batch[batch["text"].str.strip() != ""].reset_index(drop=True)
            if len(batch) > 5000:
                st.warning("Only the first 5000 rows are analysed.")
                batch = batch.head(5000)
            st.write(f"**{len(batch)} incidents** read from {len(uploads)} file(s).")
            st.dataframe(
                batch.head(5),
                hide_index=True,
                alt="Preview of the first five incident records read from the uploaded files",
            )

            if st.button("Run batch analysis", type="primary"):
                try:
                    with st.spinner("Analysing all incidents - this can take a minute for large files..."):
                        predictions = classifier.predict_many(list(batch["text"]), threshold)
                        result_table = pd.concat([batch, predictions], axis=1)
                        result_table["oil_gas_keywords"] = [
                            oil_gas_relevance(text) for text in batch["text"]
                        ]
                        equipment_list, factor_list = [], []
                        if not fast_mode:
                            for text in batch["text"]:
                                analysis = analyze_incident(text)
                                equipment_list.append("; ".join(analysis["equipment"]))
                                factor_list.append(
                                    "; ".join(factor["factor"] for factor in analysis["factors"])
                                )
                            result_table["equipment"] = equipment_list
                            result_table["factors"] = factor_list
                        st.session_state["batch_result"] = result_table
                except LookupError as error:
                    st.error(str(error))

    if "batch_result" in st.session_state:
        results = st.session_state["batch_result"].copy()
        st.divider()

        f1, f2, f3 = st.columns(3)
        category_filter = f1.multiselect("Show categories", sorted(results["category"].unique()),
                                         default=sorted(results["category"].unique()))
        only_og = f2.checkbox("Only likely oil & gas (keyword filter)")
        only_review = f3.checkbox("Only incidents that require review")
        view = results[results["category"].isin(category_filter)]
        if only_og:
            view = view[view["oil_gas_keywords"] == "likely"]
        if only_review:
            view = view[view["status"].str.startswith("Requires")]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Incidents shown", len(view))
        m2.metric("Require review", f"{(view['status'].str.startswith('Requires')).mean() * 100:.1f}%" if len(view) else "-")
        m3.metric("Likely oil & gas", int((view["oil_gas_keywords"] == "likely").sum()))
        m4.metric("Average confidence", f"{view['confidence'].mean() * 100:.0f}%" if len(view) else "-")

        if len(view) > 0:
            chart1, chart2 = st.columns(2)
            with chart1:
                counts = view["category"].value_counts().reset_index()
                counts.columns = ["Category", "Incidents"]
                figure = px.bar(counts.iloc[::-1], x="Incidents", y="Category", orientation="h",
                                title="Incidents per category", color_discrete_sequence=[GREEN])
                figure.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(figure, alt="Incident counts by predicted category")
            with chart2:
                if "factors" in view.columns:
                    factor_counts = {}
                    for entry in view["factors"]:
                        for name in str(entry).split("; "):
                            if name:
                                factor_counts[name] = factor_counts.get(name, 0) + 1
                    if factor_counts:
                        factor_table = pd.DataFrame(list(factor_counts.items()), columns=["Factor group", "Incidents"])
                        figure = px.bar(factor_table.sort_values("Incidents"), x="Incidents", y="Factor group",
                                        orientation="h", title="Contributing factor groups",
                                        color_discrete_sequence=[GREEN])
                        figure.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
                        st.plotly_chart(
                            figure,
                            alt="Incident counts by detected contributing-factor group",
                        )
                    else:
                        st.caption("No factor groups detected in these incidents.")
                else:
                    st.caption("Factor chart is not available in fast mode.")

            if "equipment" in view.columns:
                equipment_counts = {}
                for entry in view["equipment"]:
                    for name in str(entry).split("; "):
                        if name:
                            equipment_counts[name] = equipment_counts.get(name, 0) + 1
                if equipment_counts:
                    equipment_table = pd.DataFrame(list(equipment_counts.items()), columns=["Equipment", "Mentions"])
                    equipment_table = equipment_table.sort_values("Mentions", ascending=False).head(12)
                    figure = px.bar(equipment_table.iloc[::-1], x="Mentions", y="Equipment", orientation="h",
                                    title="Most mentioned equipment", color_discrete_sequence=[GREEN])
                    figure.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(
                        figure,
                        alt="Most frequently mentioned equipment in the filtered incidents",
                    )

        st.markdown("##### Results table")
        st.dataframe(
            view,
            hide_index=True,
            alt="Filtered incident classifications, confidence scores and extracted indicators",
        )
        st.download_button("Download results (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="incident_analysis_results.csv", mime="text/csv")

# TAB 3
with tab3:
    st.subheader("Model performance")
    summary_file = PROCESSED / "model_summary.json"
    if not summary_file.exists():
        st.info("Run Notebook 03 to create the evaluation files.")
    else:
        summary = json.loads(summary_file.read_text())
        st.markdown(f"**Final model:** {summary['winner']}  |  rows (train / validation / test): "
                    f"{summary['rows_train_val_test']}  |  classes: {', '.join(summary['classes'])}")
        test = summary["test"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test macro-F1", test["macro-F1"])
        k2.metric("Test accuracy", test["accuracy"])
        k3.metric("Macro precision", test["macro-precision"])
        k4.metric("Macro recall", test["macro-recall"])

        st.markdown("##### Model comparison on the validation set")
        validation = pd.read_csv(PROCESSED / "model_results_validation.csv", index_col=0)
        st.dataframe(
            validation,
            alt="Validation-set metrics comparing the candidate classification models",
        )

        experiments_file = PROCESSED / "model_results_experiments.csv"
        if experiments_file.exists():
            st.markdown("##### Are the models only copying our keyword rules?")
            experiments = pd.read_csv(experiments_file, index_col=0)
            long_table = experiments.reset_index().melt(id_vars="index", var_name="Model", value_name="macro-F1")
            figure = px.bar(long_table, x="index", y="macro-F1", color="Model", barmode="group",
                            labels={"index": "Text given to the model"}, range_y=[0, 1])
            figure.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(
                figure,
                alt="Macro-F1 scores with normal text compared with scores after rule keywords are masked",
            )
            st.warning("The labels were produced by keyword rules. Scores with the **normal text** are therefore a "
                       "ceiling. With the **rule words hidden** the models must use context, which is a more honest "
                       "estimate. Compare both when you report results.")

        matrix_image = PROCESSED / "confusion_matrix_test.png"
        if matrix_image.exists():
            st.markdown("##### Confusion matrix (test set)")
            st.image(
                str(matrix_image),
                alt="Test-set confusion matrices showing category counts and row-normalized results",
            )
        else:
            st.info("Run the model training notebook again to save the test-set confusion matrix.")

# TAB 4
with tab4:
    st.subheader("Project notes")
    st.markdown("""
**What it does**
1. Reads CSV, Excel, PDF and TXT files (including BSEE accident investigation forms).
2. Cleans the text with NLTK and predicts an **incident category** with a trained classifier.
3. Extracts **equipment**, **cause phrases** and **contributing factor groups**.
4. Marks each factor as *Explicitly Reported* or *Text-Inferred (Requires Review)*, and flags low-confidence predictions for human review.

**Data**: OSHA fatality and catastrophe summaries (FY15, FY16) and a BSEE accident investigation report.

**Model validation**: the training labels were largely generated by keyword rules. The 142-row annotation sample is not a completed, independently double-annotated gold standard; its second annotator column is blank. The displayed scores therefore describe agreement with draft labels, not verified real-world predictive accuracy.

**Limitations**
- This is a **decision-support prototype**. It does not replace a formal accident investigation.
- The classifier learned from **one-sentence OSHA descriptions**. Long reports (like BSEE) are handled with the report's own check-boxes and with rule-based extraction instead.
- The oil & gas subset in the training data is small. *Toxic / asphyxiation* incidents were merged into "Other / Rare" because there were too few examples.
- Equipment and factor extraction uses keyword lists and can miss or over-report items. Always review the results.
- Scanned PDFs (images) are not readable without OCR.
- The OSHA sample files used in this project are also the model's training data, so results on them are better than on new data.
""")
