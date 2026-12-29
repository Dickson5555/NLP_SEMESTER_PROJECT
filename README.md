# Oil and Gas Safety Incident Analyzer

**A UMaT NLP semester-project prototype for classifying safety incident reports
and surfacing reported contributing factors.**

| | |
|---|---|
| **University** | University of Mines and Technology, Tarkwa |
| **Faculty** | Computing and Mathematical Sciences |
| **Students** | Antiri Dickson (FCM.41.023.025.24); Saaka Najilawu (FCM.41.023.080.24) |
| **Supervisor** | Miss Audery Asante |

> **Decision-support prototype:** this project organises information already
> present in incident reports. It does not replace a formal investigation or
> determine an incident's definitive physical root cause. Predictions and
> text-inferred factors must be checked by a qualified safety professional.

## Project at a glance

Incident reports contain useful safety information, but much of it is recorded
as free text. This project brings a reproducible text-processing workflow and a
small interactive application together to help explore those narratives.

The prototype can:

- classify short descriptions into seven incident categories;
- show prediction confidence, likely alternatives and words supporting the
  selected class;
- identify equipment mentions, cause phrases and contributing-factor groups;
- distinguish factors stated in investigation cause sections from factors
  inferred from narrative text;
- read supported CSV, Excel, PDF and text inputs, and export batch results;
- parse selected fields and checked boxes from BSEE Form 2010 reports.

The workflow follows the concept paper's focus on TF-IDF, traditional machine
learning, incident classification, reported contributing factors and a
Streamlit decision-support interface.

## Start the application

From the project root in PowerShell:

```powershell
# Only if the project does not already have a virtual environment:
py -3 -m venv .venv

.\.venv\Scripts\Activate.ps1
python -m ensurepip --upgrade
python -m pip install -r requirements.txt
python -m streamlit run app\app.py
```

Use Python 3.12 or newer. The project was tested with Python 3.14.
The app downloads any missing NLTK data on the first analysis. If you prefer
to prepare it before launching, run `python scripts\download_nltk_resources.py`
once from the project root. Downloaded datasets are stored in the normal NLTK
data directory, not in this repository.

In the app:

1. Use **Analyze one** to paste a description or upload a report.
2. Use **Analyze a dataset** to upload CSV, Excel or table-style PDF files,
   review the batch, filter results and download a CSV.
3. Use **Model evaluation** to inspect saved validation results, test metrics
   and the test confusion matrix.
4. Use **Project notes** for the system's scope and limitations.

The human-review threshold in the sidebar flags low-confidence predictions; it
does not make the prediction reliable simply because it passes the threshold.

## Deploy on Streamlit Community Cloud

The app entry point is `app/app.py`; dependencies are declared in the root
`requirements.txt`. To deploy:

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) and connect the
   GitHub account that can access this repository.
2. Select **Create app** and choose **Yup, I have an app**.
3. Set the repository to `Dickson5555/NLP_SEMESTER_PROJECT`, the branch to
   `main`, and the app file to `app/app.py`.
4. In **Advanced settings**, choose Python **3.14** to match the tested local
   environment, then deploy. No app secrets are required.

The first analysis downloads NLTK datasets, so the deployed app needs outbound
internet access when it performs its first text analysis. After deployment,
check the app's build and runtime logs in Streamlit Community Cloud if startup
or dependency installation fails.

## Reproduce the analysis

From the activated project environment, start Jupyter in the project root:

```powershell
python -m jupyter notebook
```

Run the notebooks from the project root, in order:

1. `notebooks/data_exploration.ipynb` — inspect OSHA and BSEE source files,
   build the combined incident table and prepare draft category labels.
2. `notebooks/data_preprocessing.ipynb` — clean narratives and extract
   equipment, cause phrases and factor indicators.
3. `notebooks/model_training.ipynb` — compare classifiers, evaluate the
   selected model and export the model bundle and result tables.

Run `python scripts\download_nltk_resources.py` once before the preprocessing
notebook if the NLTK data has not already been set up. Run notebook cells from
top to bottom. To rebuild the saved test confusion matrix after training:

```powershell
python scripts\generate_confusion_matrix.py
```

To run the project checks:

```powershell
python -m unittest discover -s tests -v
```

## Results and interpretation

The saved model bundle uses **Logistic Regression with TF-IDF**. In the
currently saved evaluation, it reports:

| Test metric | Result |
|---|---:|
| Accuracy | 96.6% |
| Macro precision | 95.8% |
| Macro recall | 96.9% |
| Macro F1-score | 96.1% |

These are scores against labels that were largely created with keyword rules.
They measure how well the model reproduces that draft labelling process; they
are **not** evidence of equivalent accuracy on independently verified real
incidents. The keyword-masking experiment in the evaluation notebook and app
illustrates this limitation. Report both the scores and this qualification.

The labelled sample contains 142 records, but it is not a completed,
independently double-annotated gold standard. The second annotator column is
intentionally blank; do not report inter-annotator agreement until a second
reviewer labels the sample independently using the codebook below.

## Incident-category codebook

Choose the most specific category supported by the narrative. Use **Other /
Rare** when the description does not clearly fit another class.

| Category | Apply when the report primarily describes |
|---|---|
| Caught/Crushed | Crushing, entanglement, engulfment or being trapped by equipment or material |
| Electrocution | Contact with electric current or an energized source |
| Fall | A person falling to a lower level or onto a surface |
| Fire/Explosion | Fire, flame, burn, flash fire or explosion |
| Other / Rare | Toxic exposure, asphyxiation or an event outside the other classes |
| Struck-by Object | A person struck by a moving, falling or ejected object |
| Vehicle/Transport | A road, rail or on-site vehicle/transport collision or incident |

## How the project is organized

```text
app/       Streamlit interface and UMaT branding asset
src/       Shared text processing, classification, extraction and file readers
notebooks/ Data preparation, preprocessing and model-training workflow
data/raw/  Source OSHA and BSEE files
data/processed/
           Prepared records, annotation sample and evaluation outputs
models/    Exported classifier bundle used by the app
scripts/   NLTK setup and reproducible artifact-maintenance scripts
tests/     Focused application and file-loading checks
```

The app's core flow is:

```text
Incident text or file
        |
        v
    File reader
        |
        v
  Cleaned text
    /       \
   v         v
TF-IDF     Equipment, cause phrases
model      and contributing factors
    \       /
     v     v
Reviewable results
```

## Data, methods and limitations

- The included source material contains OSHA FY15/FY16 incident summaries and
  a BSEE accident investigation report. The project's preprocessing notebook
  documents source selection and filtering.
- The classifier is trained mainly on short OSHA descriptions. Long BSEE
  narratives are handled using report form fields and rule-based extraction;
  they are not an equivalent held-out test of the classifier.
- Extracted equipment and contributing factors use text patterns and keyword
  groups. They may miss or over-report items.
- A factor marked **Text-Inferred (Requires Review)** is a possible indicator,
  not a confirmed cause. A factor marked **Explicitly Reported** is found in a
  report's own cause section.
- Scanned PDFs without a text layer need OCR, which is not included.
- Personal or confidential incident information should not be uploaded unless
  its use is authorised and consistent with applicable privacy requirements.

## Main project files

- [`app/app.py`](app/app.py) — interactive application
- [`src/classifier.py`](src/classifier.py) — single and batch predictions
- [`src/text_tools.py`](src/text_tools.py) — shared text normalization
- [`src/extraction.py`](src/extraction.py) — equipment, phrase and factor extraction
- [`src/file_loader.py`](src/file_loader.py) — CSV, Excel, PDF and TXT readers
- [`src/bsee_parser.py`](src/bsee_parser.py) — BSEE Form 2010 parser
- [`data/processed/model_summary.json`](data/processed/model_summary.json) — saved evaluation summary

## References

- Bureau of Safety and Environmental Enforcement. [Safety information](https://www.bsee.gov/).
- Kurian, D., Sattari, F., Lefsrud, L., & Ma, Y. (2020). Using machine learning
  and keyword analysis to analyze incidents and reduce risk in oil sands
  operations. *Safety Science, 130*, 104873.
  https://doi.org/10.1016/j.ssci.2020.104873
- Liu, G., Boyd, M., Yu, M., Halim, S. Z., & Quddus, N. (2021). Identifying
  causality and contributory factors of pipeline incidents by employing natural
  language processing and text mining techniques. *Process Safety and
  Environmental Protection, 152*, 37-46.
  https://doi.org/10.1016/j.psep.2021.05.036
- Occupational Safety and Health Administration. [Accident investigation
  summaries](https://www.osha.gov/ords/imis/accidentsearch.html).
- Ricketts, J., Barry, D., Guo, W., & Pelham, J. (2023). A scoping literature
  review of natural language processing application to safety occurrence
  reports. *Safety, 9*(2), 22. https://doi.org/10.3390/safety9020022
