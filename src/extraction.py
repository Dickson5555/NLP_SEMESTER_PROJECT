"""
extraction.py - rule-based extraction with NLTK.

* find_cause_phrases : sentences with "due to", "caused by", ...
* find_equipment     : equipment names found with POS tags + chunking
* categorise_factors : factor groups, tagged "Explicitly Reported" or "Text-Inferred (Requires Review)"
* oil_gas_relevance  : quick keyword score (likely / possible / no)
"""
import re
from nltk import pos_tag, RegexpParser
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from text_tools import require_nltk_resources

_lemmatizer = WordNetLemmatizer()

# cause phrases
CAUSE_TRIGGERS = ["due to", "caused by", "resulted from", "resulting from", "as a result of",
                  "because of", "failure of", "failed to", "failure to", "did not", "not following"]


def find_cause_phrases(text):
    """Return a list of (trigger, phrase) found in the text."""
    found = []
    for sentence in sent_tokenize(text):
        sentence_lower = sentence.lower()
        for trigger in CAUSE_TRIGGERS:
            position = sentence_lower.find(trigger)
            if position == -1:
                continue
            after = sentence[position + len(trigger):].split(".")[0]    # text after the trigger
            phrase = " ".join(after.split()[:8]).strip(" ,;:")           # at most 8 words
            found.append((trigger, phrase))
    return found


# equipment
chunker = RegexpParser("NP: {<JJ>*<NN|NNS|NNP|NNPS>+}")      # adjectives + nouns = noun phrase

EQUIPMENT_WORDS = ["crane", "basket", "rig", "derrick", "tank", "valve", "pipe", "pipeline", "hose",
                   "wellhead", "boom", "winch", "forklift", "truck", "vessel", "platform", "compressor",
                   "pump", "separator", "flare", "bop", "ladder", "scaffold", "line", "tong", "elevator",
                   "mv", "boat", "helicopter", "generator", "heater", "furnace", "reactor", "well"]

# Phrases ending with these words are people or events, not equipment
NOT_EQUIPMENT_ENDINGS = ["operator", "operators", "operation", "operations", "incident", "accident",
                         "worker", "workers", "explosion", "fire", "injury", "collision", "deck"]


def find_equipment(text):
    """Return a list of equipment noun phrases found in the text."""
    equipment = []
    for sentence in sent_tokenize(text):
        tree = chunker.parse(pos_tag(word_tokenize(sentence)))
        for subtree in tree.subtrees():
            if subtree.label() != "NP":
                continue
            words = []
            for word, tag in subtree.leaves():
                if word.replace("-", "").isalnum():
                    words.append(word.lower())
            if len(words) == 0 or words[-1] in NOT_EQUIPMENT_ENDINGS:
                continue
            phrase = " ".join(words)
            for word in words:
                if _lemmatizer.lemmatize(word) in EQUIPMENT_WORDS:
                    if phrase not in equipment:
                        equipment.append(phrase)
                    break
    return equipment


# factor groups
FACTOR_KEYWORDS = {
    "Procedural / Human Error": ["procedure", "failed to", "failure to", "did not", "not following", "stop work",
                                 "swa", "training", "inspection", "communication", "signal", "visual",
                                 "supervis", "error", "unsafe", "rapid", "fast", "timing", "jsa"],
    "Equipment / Mechanical Failure": ["failure of", "malfunction", "broke", "broken", "rupture", "ruptured",
                                       "leak", "fatigue", "defect", "worn", "seized", "dropped object"],
    "Corrosion / Integrity": ["corrosion", "corroded", "rust", "erosion", "crack", "integrity", "pitting"],
    "Environmental / Weather": ["swell", "wave", "wind", "storm", "weather", "icy", "ice", "lightning",
                                "sea state", "fog", "heat", "rain"],
    "Hazardous Energy / Release": ["ignit", "spark", "flammable", "gas release", "hydrocarbon", "h2s",
                                   "vapor", "fumes", "pressure", "electrocut", "power line", "explosion",
                                   "fire", "burn", "hydrogen sulfide", "asphyx", "atmosphere"],
}


def categorise_factors(text, explicit_cause_text=""):
    """Return a list of dictionaries: factor, status, keyword."""
    text_lower = text.lower()
    explicit_lower = explicit_cause_text.lower()
    results = []
    for factor, keywords in FACTOR_KEYWORDS.items():
        for keyword in keywords:
            pattern = r"\b" + re.escape(keyword)         # \b = start of a word ("ice" must not match "service")
            if re.search(pattern, explicit_lower):
                results.append({"factor": factor, "status": "Explicitly Reported", "keyword": keyword})
                break
            if re.search(pattern, text_lower):
                results.append({"factor": factor, "status": "Text-Inferred (Requires Review)", "keyword": keyword})
                break
    return results


def analyze_incident(text, explicit_cause_text=""):
    """Run the extraction steps on one incident and return a dictionary."""
    require_nltk_resources()
    return {
        "equipment": find_equipment(text),
        "cause_phrases": find_cause_phrases(text + " " + explicit_cause_text),
        "factors": categorise_factors(text, explicit_cause_text),
    }


#  oil & gas filter
STRONG = [r"oil (and|&) gas", r"oil well", r"gas well", r"well ?head", r"drill(ing)? rig", r"\brig\b",
          r"drill pipe", r"derrick", r"petroleum", r"refiner", r"crude", r"fracking|frac\b|fracturing",
          r"flowback", r"\bH2S\b|hydrogen sulfide", r"natural gas", r"workover|well ?site|well service",
          r"oil (storage )?tank", r"\bflare\b", r"oilfield|oil field"]
WEAK = [r"\boil\b", r"\bgas\b", r"\btank\b", r"\bpipeline\b", r"\bwell\b"]
EMPLOYER_WORDS = [r"drill", r"petrol", r"\boil", r"energy", r"\bgas\b", r"pipeline",
                  r"resources", r"well serv", r"oilfield"]


def _count_matches(patterns, text):
    count = 0
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            count = count + 1
    return count


def oil_gas_relevance(description, employer=""):
    """Return 'likely', 'possible' or 'no' (keyword score, same rule as Notebook 01)."""
    score = 2 * _count_matches(STRONG, description)
    score = score + min(1, _count_matches(WEAK, description))
    score = score + min(1, _count_matches(EMPLOYER_WORDS, employer))
    if score >= 2:
        return "likely"
    if score == 1:
        return "possible"
    return "no"
