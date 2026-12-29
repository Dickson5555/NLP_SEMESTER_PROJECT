"""
text_tools.py - shared text-cleaning helpers.

The notebooks and the final app both import `preprocess` from here, so a new incident
is always cleaned in exactly the same way as the training data.
"""
from functools import lru_cache

import nltk
from nltk import pos_tag
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


class NltkResourceError(LookupError):
    """Raised when required NLTK data has not been installed."""


def nltk_resource_available(resource_path):
    """Return whether an NLTK resource is available as a folder or archive."""
    for candidate in (resource_path, f"{resource_path}.zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def require_nltk_resources():
    """Make required NLTK data available, downloading missing datasets if needed."""
    missing = []
    for package, resource_path in NLTK_RESOURCES.items():
        if not nltk_resource_available(resource_path):
            missing.append(package)

    if missing:
        failed_downloads = [
            package
            for package in missing
            if not nltk.download(package, quiet=True)
        ]
        missing = [
            package
            for package, resource_path in NLTK_RESOURCES.items()
            if not nltk_resource_available(resource_path)
        ]

        if not missing:
            return

        package_list = ", ".join(missing)
        download_details = ""
        if failed_downloads:
            download_details = " NLTK could not download: " + ", ".join(failed_downloads) + "."
        raise NltkResourceError(
            f"Required NLTK data is still missing: {package_list}."
            f"{download_details} Check your internet connection, then run "
            "`python scripts/download_nltk_resources.py` from the project root."
        )

# Acronyms that must never be lowercased or removed
KEEP_ACRONYMS = ["H2S", "BOP", "CCO", "MV", "SWA", "API", "JSA", "FPSO", "LTA", "OSHA", "BSEE"]

_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=1)
def _english_stop_words():
    require_nltk_resources()
    words = set(stopwords.words("english"))
    words.discard("not")
    words.discard("no")
    return words


def _wordnet_pos(tag):
    """Translate an NLTK POS tag (e.g. 'VBD') into the letter the lemmatizer understands."""
    if tag.startswith("V"):
        return "v"
    if tag.startswith("J"):
        return "a"
    if tag.startswith("R"):
        return "r"
    return "n"


def preprocess(text):
    """Clean one text: tokenize, lowercase, drop stop-words/punctuation, lemmatize."""
    require_nltk_resources()
    stop_words = _english_stop_words()
    tagged = pos_tag(word_tokenize(str(text)))
    clean_words = []
    for word, tag in tagged:
        if word.upper() in KEEP_ACRONYMS:
            clean_words.append(word.upper())
            continue
        word = word.lower()
        if not word.isalpha() or word in stop_words or len(word) < 2:
            continue
        clean_words.append(_lemmatizer.lemmatize(word, _wordnet_pos(tag)))
    return " ".join(clean_words)
