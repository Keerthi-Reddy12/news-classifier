import math
import re
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

label_map = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

model = joblib.load("ag_news_classifier.joblib")

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.replace("\\b", " ").replace("\\", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def estimate_confidence(clf, cleaned_text: str) :
    if hasattr(clf, "predict_proba") :
        probs = clf.predict_proba([cleaned_text])[0]
        return round(float(max(probs)) * 100, 1)
    if hasattr(clf, "decision_function") :
        scores = clf.decision_function([cleaned_text])[0]
        exp_scores = [math.exp(s) for s in scores]
        total = sum(exp_scores)
        return round((max(exp_scores) / total) * 100, 1)
    return None

@app.route("/", methods=["GET", "POST"])
def index() :
    headline = ""
    prediction = None
    confidence = None

    if request.method == "POST" :
        headline = request.form.get("headline", "").strip()
        if headline :
            cleaned = clean_text(headline)
            pred_id = int(model.predict([cleaned])[0])
            prediction = label_map.get(pred_id, "Unknown")
            confidence = estimate_confidence(model, cleaned)
    return render_template(
        "index.html",
        headline = headline,
        prediction = prediction,
        confidence = confidence,
    )

if __name__ == "__main__" :
    app.run(debug=True)