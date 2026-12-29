"""
classifier.py - loads the model trained in model_training.ipynb and predicts the category of an incident.
"""
from pathlib import Path
import joblib
import pandas as pd
from text_tools import preprocess


class IncidentClassifier:
    def __init__(self, model_path):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]                  # the winning classifier
        self.explainer = bundle["explainer"]          # Logistic Regression used for "supporting words"
        self.classes = bundle["classes"]
        self.model_name = bundle["model_name"]
        self.review_threshold = bundle["review_threshold"]
        self.trained_on_rows = bundle["trained_on_rows"]

    # explanation
    def explain(self, text, class_name, top_n=5):
        """Words of the text that pushed the model toward `class_name`."""
        vectorizer = self.explainer.named_steps["tfidf"]
        classifier = self.explainer.named_steps["clf"]
        words = vectorizer.get_feature_names_out()
        row = vectorizer.transform([preprocess(text)]).toarray()[0]
        class_number = list(classifier.classes_).index(class_name)
        contributions = row * classifier.coef_[class_number]
        result = []
        for position in contributions.argsort()[::-1][:top_n]:
            if contributions[position] > 0:
                result.append((str(words[position]), round(float(contributions[position]), 3)))
        return result

    # one text
    def predict(self, text, review_threshold=None):
        """Classify one description. Returns a dictionary."""
        if review_threshold is None:
            review_threshold = self.review_threshold
        probabilities = self.model.predict_proba([preprocess(text)])[0]
        order = probabilities.argsort()[::-1]
        best_class = self.model.classes_[order[0]]
        confidence = round(float(probabilities[order[0]]), 3)

        status = "Model prediction"
        if confidence < review_threshold:
            status = "Requires Review (low confidence)"
        return {
            "category": best_class,
            "confidence": confidence,
            "status": status,
            "top_3": [(self.model.classes_[i], round(float(probabilities[i]), 3)) for i in order[:3]],
            "supporting_words": self.explain(text, best_class),
        }

    # many texts
    def predict_many(self, texts, review_threshold=None):
        """Classify a list of texts. Returns a DataFrame (category, confidence, status)."""
        if review_threshold is None:
            review_threshold = self.review_threshold
        cleaned = []
        for text in texts:
            cleaned.append(preprocess(text))
        probabilities = self.model.predict_proba(cleaned)
        rows = []
        for row in probabilities:
            best = row.argmax()
            confidence = round(float(row[best]), 3)
            status = "Model prediction"
            if confidence < review_threshold:
                status = "Requires Review (low confidence)"
            rows.append({"category": self.model.classes_[best], "confidence": confidence, "status": status})
        return pd.DataFrame(rows)
