from transformers import pipeline

_classifier = None

def get_classifier():
    global _classifier

    if _classifier is None:
        _classifier = pipeline(
            task="sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )

    return _classifier


def analyze(text):
    result = get_classifier()(text)[0]

    label = result["label"]

    if label == "POSITIVE":
        emoji = "😊"
    else:
        emoji = "😡"

    return {
        "label": label.title(),
        "emoji": emoji,
        "score": float(result["score"])
    }