"""
bsee_parser.py - read a BSEE accident-investigation report (the 4-page "Form 2010" PDF).

Page 1 has check-boxes (incident type, injuries, cause...).  Pages 2-3 have written sections.
We find every checked box (an 'X') and read the label printed to its right.
"""
import io
import re
import pdfplumber


def get_x(word):
    """Helper: horizontal position of a word (used for sorting)."""
    return word["x0"]


def label_next_to(x_mark, words):
    """Return the label printed to the right of a checkbox 'X' on the same line."""
    same_line = []
    for word in words:
        same_height = abs(word["top"] - x_mark["top"]) < 4
        to_the_right = word["x0"] > x_mark["x1"]
        if same_height and to_the_right:
            same_line.append(word)
    if len(same_line) == 0:
        return None
    same_line.sort(key=get_x)
    if same_line[0]["x0"] - x_mark["x1"] > 140:      # the label must start close to the X
        return None
    label_words = [same_line[0]]
    for word in same_line[1:]:
        if word["x0"] - label_words[-1]["x1"] < 7:   # neighbouring words belong to the same label
            label_words.append(word)
        else:
            break
    return " ".join(w["text"] for w in label_words)


# Start of a printed label -> which form field it belongs to
FIELD_OF = {"CRANE": "incident_type", "OTHER LIFTING": "incident_type", "FIRE": "incident_type",
            "EXPLOSION": "incident_type", "POLLUTION": "incident_type", "COLLISION": "incident_type",
            "BLOWOUT": "incident_type", "FATALITY": "injury",
            "REQUIRED EVACUATION": "injury", "OTHER INJURY": "injury", "FIRST AID": "injury",
            "PRODUCTION": "operation", "WORKOVER": "operation", "DRILLING": "operation", "COMPLETION": "operation",
            "DEVELOPMENT/PRODUCTION": "activity", "EXPLORATION": "activity",
            "HUMAN ERROR": "cause_box", "EQUIPMENT FAILURE": "cause_box", "WEATHER RELATED": "cause_box",
            "EXTERNAL DAMAGE": "cause_box", "SLIP/TRIP/FALL": "cause_box", "LEAK": "cause_box"}

# Form check-box -> readable category used in the app
FORM_TYPE_TO_CATEGORY = {"CRANE": "Lifting / Crane", "OTHER LIFTING": "Lifting / Other", "FIRE": "Fire",
                         "EXPLOSION": "Explosion", "POLLUTION": "Pollution / Spill",
                         "COLLISION": "Collision", "BLOWOUT": "Blowout", "FATALITY": "Fatality"}

# Form "cause" box -> factor group (same names as the NLP factor groups)
CAUSE_BOX_TO_FACTOR = {"HUMAN ERROR": "Procedural / Human Error", "EQUIPMENT FAILURE": "Equipment / Mechanical Failure",
                       "WEATHER RELATED": "Environmental / Weather", "EXTERNAL DAMAGE": "External Damage",
                       "SLIP/TRIP/FALL": "Slip / Trip / Fall", "LEAK": "Equipment / Mechanical Failure"}


def is_bsee_report(text):
    """True if the text looks like a BSEE/MMS Form 2010 accident investigation report."""
    upper = text.upper()
    return "ACCIDENT INVESTIGATION REPORT" in upper and "17. INVESTIGATION FINDINGS" in upper


def first_match(pattern, text, group=1):
    """Return one regex group, or '' if the pattern is not found."""
    match = re.search(pattern, text)
    if match is None:
        return ""
    return match.group(group).strip()


def get_section(text, start_marker, end_marker):
    """Return the text between two markers (for example between '17.' and '18.')."""
    match = re.search(start_marker + r"(.*?)" + end_marker, text, re.S)
    if match is None:
        return ""
    return re.sub(r"\s+", " ", match.group(1)).strip()


def parse_bsee_report(data):
    """Read a BSEE report PDF (bytes). Returns a dictionary with meta, checked boxes and sections."""
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages_text = [(page.extract_text() or "") for page in pdf.pages]
        page1_words = pdf.pages[0].extract_words()

    #checked boxes
    checked = {}
    for word in page1_words:
        if word["text"] != "X":
            continue
        label = label_next_to(word, page1_words)
        if not label:
            continue
        field_name = "other"
        for start_of_label in FIELD_OF:
            if label.upper().startswith(start_of_label):
                field_name = FIELD_OF[start_of_label]
        checked.setdefault(field_name, []).append(label)

    #text sections
    full_text = "\n".join(pages_text)
    full_text = re.sub(r"MMS - FORM 2010 PAGE: \d+ OF \d+\s*EV2010R\s*\d{2}-[A-Z]{3}-\d{4}", " ", full_text)

    meta = {
        "date": first_match(r"DATE:\s*(\d{2}-[A-Z]{3}-\d{4})", full_text),
        "time": first_match(r"TIME:\s*(\d{4})", full_text),
        "operator": first_match(r"2\. OPERATOR:\s*(.+)", full_text),
        "lease": first_match(r"LEASE:\s*(\w+)", full_text),
        "area": first_match(r"AREA:\s*(\w+)", full_text),
        "block": first_match(r"BLOCK:\s*(\d+)", full_text),
    }
    sections = {
        "findings": get_section(full_text, r"17\. INVESTIGATION FINDINGS:", r"18\. LIST THE PROBABLE"),
        "probable_cause": get_section(full_text, r"18\. LIST THE PROBABLE CAUSE\(S\) OF ACCIDENT:", r"19\. LIST THE CONTRIBUTING"),
        "contributing_cause": get_section(full_text, r"19\. LIST THE CONTRIBUTING CAUSE\(S\) OF ACCIDENT:", r"20\. LIST THE ADDITIONAL"),
        "recommendations": get_section(full_text, r"RECURRANCE NARRATIVE:", r"23\. POSSIBLE"),
    }

    #readable summary from the check-boxes
    form_categories = []
    for label in checked.get("incident_type", []):
        for key in FORM_TYPE_TO_CATEGORY:
            if label.upper().startswith(key):
                form_categories.append(FORM_TYPE_TO_CATEGORY[key])
    form_factors = []
    for label in checked.get("cause_box", []):
        for key in CAUSE_BOX_TO_FACTOR:
            if label.upper().startswith(key):
                form_factors.append(CAUSE_BOX_TO_FACTOR[key])

    return {"meta": meta, "checked": checked, "sections": sections,
            "form_categories": form_categories, "form_factors": form_factors}
