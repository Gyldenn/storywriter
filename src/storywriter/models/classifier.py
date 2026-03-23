"""
ShakespeareClassifier — fine-tuned RoBERTa that predicts whether a text
is in Shakespeare's style.

    clf = ShakespeareClassifier.from_pretrained("outputs/models/roberta-classifier")
    result = clf.predict("To be, or not to be, that is the question")
    # {"label": "shakespeare", "score": 0.97}
"""

from __future__ import annotations

from typing import Union

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABEL_MAP = {0: "non-shakespeare", 1: "shakespeare"}


class ShakespeareClassifier:
    """Binary classifier: Shakespeare-style (1) vs. non-Shakespeare (0).

    Parameters
    ----------
    model : AutoModelForSequenceClassification
    tokenizer : AutoTokenizer
    device : str
    threshold : float
        Decision threshold for the positive class (default 0.5).
    """

    def __init__(self, model, tokenizer, device: str = "cuda", threshold: float = 0.5):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.threshold = threshold
        self.model.eval()

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str | None = None,
        threshold: float = 0.5,
    ) -> "ShakespeareClassifier":
        """Load the classifier from a local directory or Hugging Face Hub.

        Parameters
        ----------
        model_path : str
            Path or Hub ID of the saved RoBERTa classifier.
        device : str, optional
            ``"cuda"`` or ``"cpu"``. Defaults to CUDA when available.
        threshold : float
            Decision threshold for the Shakespeare class.

        Returns
        -------
        ShakespeareClassifier
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        return cls(model=model, tokenizer=tokenizer, device=device, threshold=threshold)

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, text: str, max_length: int = 512) -> dict:
        """Classify a single text sample.

        Parameters
        ----------
        text : str
            Input text to classify.
        max_length : int
            Maximum token length (longer texts are truncated).

        Returns
        -------
        dict
            ``{"label": str, "score": float, "label_id": int}``
            where ``score`` is the probability of the predicted class.
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)[0].cpu()
        shakespeare_prob = probs[1].item()
        predicted_id = int(shakespeare_prob >= self.threshold)

        return {
            "label": LABEL_MAP[predicted_id],
            "label_id": predicted_id,
            "score": shakespeare_prob if predicted_id == 1 else probs[0].item(),
            "shakespeare_probability": shakespeare_prob,
        }

    def predict_batch(
        self, texts: list[str], max_length: int = 512, batch_size: int = 16
    ) -> list[dict]:
        """Classify a list of texts in mini-batches.

        Parameters
        ----------
        texts : list[str]
            Texts to classify.
        max_length : int
            Token truncation length.
        batch_size : int
            Number of texts processed per forward pass.

        Returns
        -------
        list[dict]
            One result dict per input text (same format as :meth:`predict`).
        """
        results = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits

            probs = torch.softmax(logits, dim=-1).cpu()
            for p in probs:
                shk_prob = p[1].item()
                pred_id = int(shk_prob >= self.threshold)
                results.append({
                    "label": LABEL_MAP[pred_id],
                    "label_id": pred_id,
                    "score": shk_prob if pred_id == 1 else p[0].item(),
                    "shakespeare_probability": shk_prob,
                })

        return results

    def score_dataset(self, texts: list[str], labels: list[int]) -> dict:
        """Evaluate classifier performance on a labeled dataset.

        Parameters
        ----------
        texts : list[str]
        labels : list[int]
            Ground truth labels (0 = non-Shakespeare, 1 = Shakespeare).

        Returns
        -------
        dict
            Accuracy, precision, recall, F1 (macro average).
        """
        from sklearn.metrics import accuracy_score, classification_report

        predictions = self.predict_batch(texts)
        pred_labels = [p["label_id"] for p in predictions]

        report = classification_report(
            labels, pred_labels, target_names=list(LABEL_MAP.values()), output_dict=True
        )
        return {
            "accuracy": accuracy_score(labels, pred_labels),
            "classification_report": report,
        }
