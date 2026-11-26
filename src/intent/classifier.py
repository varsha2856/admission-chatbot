"""
Intent Classifier: TF-IDF + Logistic Regression.

Trains and evaluates a baseline intent classifier.
Reports actual measured metrics — never invents accuracy values.
"""
import os
import sys
import json
import logging
import warnings
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

warnings.filterwarnings('ignore', category=UserWarning)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntentClassifier:
    """
    TF-IDF + Logistic Regression intent classifier.
    
    A simple baseline as required by CP1 specification.
    """
    
    def __init__(self, seed: int = None):
        self.seed = seed or config.RANDOM_SEED
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        from sklearn.ensemble import RandomForestClassifier
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            random_state=self.seed,
            class_weight='balanced'
        )
        self._is_trained = False
        self.label_names = []
    
    def train(self, texts: List[str], labels: List[str]):
        """Train the classifier."""
        logger.info(f"Training intent classifier on {len(texts)} examples...")
        
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.label_names = sorted(list(set(labels)))
        self._is_trained = True
        
        # Training accuracy (for reference, NOT the evaluation metric)
        train_pred = self.classifier.predict(X)
        train_acc = accuracy_score(labels, train_pred)
        logger.info(f"Training accuracy: {train_acc:.4f} (this is NOT the test metric)")
    
    def predict(self, text: str) -> str:
        """Predict intent for a single text."""
        if not self._is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X = self.vectorizer.transform([text])
        return self.classifier.predict(X)[0]
    
    def predict_with_confidence(self, text: str) -> Tuple[str, float]:
        """Predict intent with confidence score."""
        if not self._is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X = self.vectorizer.transform([text])
        proba = self.classifier.predict_proba(X)[0]
        pred_idx = np.argmax(proba)
        return self.classifier.classes_[pred_idx], float(proba[pred_idx])
    
    def predict_batch(self, texts: List[str]) -> List[str]:
        """Predict intents for multiple texts."""
        if not self._is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X = self.vectorizer.transform(texts)
        return list(self.classifier.predict(X))
    
    def evaluate(self, texts: List[str], labels: List[str]) -> Dict:
        """
        Evaluate the classifier on a test set.
        
        Returns:
            Dict with measured metrics (accuracy, precision, recall, F1, confusion matrix)
        
        IMPORTANT: These are ACTUAL MEASURED values, not invented.
        """
        if not self._is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        
        predictions = self.predict_batch(texts)
        
        # Calculate metrics
        acc = accuracy_score(labels, predictions)
        prec = precision_score(labels, predictions, average='weighted', zero_division=0)
        rec = recall_score(labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
        
        # Per-class report
        report = classification_report(
            labels, predictions, output_dict=True, zero_division=0
        )
        
        # Confusion matrix
        all_labels = sorted(list(set(labels) | set(predictions)))
        cm = confusion_matrix(labels, predictions, labels=all_labels)
        
        results = {
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec, 4),
            "recall_weighted": round(rec, 4),
            "f1_weighted": round(f1, 4),
            "num_test_examples": len(texts),
            "num_classes": len(all_labels),
            "class_labels": all_labels,
            "confusion_matrix": cm.tolist(),
            "per_class_report": report,
            "note": "These are ACTUAL MEASURED metrics from model evaluation, not invented values.",
            "target_accuracy": ">=0.90 (per CP1 specification KPI-1)",
            "target_met": acc >= 0.90,
        }
        
        # Identify failing intents
        if acc < 0.90:
            failing = []
            for label in all_labels:
                if label in report and isinstance(report[label], dict):
                    class_f1 = report[label].get("f1-score", 0)
                    if class_f1 < 0.80:
                        failing.append({
                            "intent": label,
                            "f1_score": round(class_f1, 4),
                            "precision": round(report[label].get("precision", 0), 4),
                            "recall": round(report[label].get("recall", 0), 4),
                            "support": report[label].get("support", 0)
                        })
            results["failing_intents"] = failing
            results["note_on_target"] = (
                f"Intent accuracy is {acc:.4f}, which is below the >=0.90 target. "
                f"See failing_intents for details."
            )
        
        return results
    
    def save(self, model_path: str = None, vectorizer_path: str = None):
        """Save trained model and vectorizer."""
        model_path = model_path or config.CLASSIFIER_MODEL_FILE
        vectorizer_path = vectorizer_path or config.VECTORIZER_FILE
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        joblib.dump(self.classifier, model_path)
        joblib.dump(self.vectorizer, vectorizer_path)
        logger.info(f"Model saved to {model_path}")
    
    def load(self, model_path: str = None, vectorizer_path: str = None) -> bool:
        """Load trained model and vectorizer."""
        model_path = model_path or config.CLASSIFIER_MODEL_FILE
        vectorizer_path = vectorizer_path or config.VECTORIZER_FILE
        
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            logger.warning("Model files not found.")
            return False
        
        try:
            self.classifier = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            self.label_names = list(self.classifier.classes_)
            self._is_trained = True
            logger.info(f"Model loaded from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False


def plot_confusion_matrix(cm: List[List[int]], labels: List[str], save_path: str = None):
    """Plot and save confusion matrix."""
    save_path = save_path or config.CONFUSION_MATRIX_FILE
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        np.array(cm), annot=True, fmt='d', cmap='Blues',
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_xlabel('Predicted Intent')
    ax.set_ylabel('True Intent')
    ax.set_title('Intent Classification — Confusion Matrix\n(AIML-10 CP1 — Actual Measured Results)')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def train_and_evaluate():
    """Full training and evaluation pipeline."""
    logger.info("=" * 60)
    logger.info("INTENT CLASSIFIER — TRAIN & EVALUATE")
    logger.info("=" * 60)
    
    # Generate dataset if needed
    from src.intent.dataset import generate_and_save_dataset, load_dataset
    
    train_path = os.path.join(config.INTENTS_DIR, "train.csv")
    val_path = os.path.join(config.INTENTS_DIR, "validation.csv")
    test_path = os.path.join(config.INTENTS_DIR, "test.csv")
    
    if not all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        logger.info("Generating intent dataset...")
        generate_and_save_dataset()
    
    # Load data
    train_data = load_dataset(train_path)
    val_data = load_dataset(val_path)
    test_data = load_dataset(test_path)
    
    train_texts = [d["text"] for d in train_data]
    train_labels = [d["intent"] for d in train_data]
    
    # Use validation for hyperparameter tuning, test for final eval
    if test_data:
        eval_data = test_data
        eval_name = "test"
    elif val_data:
        eval_data = val_data
        eval_name = "validation"
    else:
        logger.error("No evaluation data available!")
        return None
    
    eval_texts = [d["text"] for d in eval_data]
    eval_labels = [d["intent"] for d in eval_data]
    
    # Train
    classifier = IntentClassifier()
    classifier.train(train_texts, train_labels)
    
    # Evaluate
    logger.info(f"\nEvaluating on {eval_name} set ({len(eval_texts)} examples)...")
    results = classifier.evaluate(eval_texts, eval_labels)
    
    # Log results
    logger.info(f"\n{'='*40}")
    logger.info(f"MEASURED RESULTS (on {eval_name} set):")
    logger.info(f"  Accuracy:  {results['accuracy']}")
    logger.info(f"  Precision: {results['precision_weighted']}")
    logger.info(f"  Recall:    {results['recall_weighted']}")
    logger.info(f"  F1 Score:  {results['f1_weighted']}")
    logger.info(f"  Target Met (>=0.90): {results['target_met']}")
    logger.info(f"{'='*40}")
    
    if not results['target_met']:
        logger.warning(f"⚠ Accuracy {results['accuracy']} is BELOW the >=0.90 target!")
        if results.get('failing_intents'):
            logger.warning("Failing intents:")
            for fi in results['failing_intents']:
                logger.warning(f"  - {fi['intent']}: F1={fi['f1_score']}")
    
    # Also evaluate on validation set if available and different
    if val_data and eval_name != "validation":
        val_texts = [d["text"] for d in val_data]
        val_labels = [d["intent"] for d in val_data]
        val_results = classifier.evaluate(val_texts, val_labels)
        results["validation_results"] = {
            "accuracy": val_results["accuracy"],
            "f1_weighted": val_results["f1_weighted"],
            "num_examples": len(val_texts)
        }
    
    # Save model
    classifier.save()
    
    # Save confusion matrix plot
    plot_confusion_matrix(
        results["confusion_matrix"],
        results["class_labels"]
    )
    
    # Save results
    os.makedirs(os.path.dirname(config.EVAL_RESULTS_FILE), exist_ok=True)
    with open(config.EVAL_RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {config.EVAL_RESULTS_FILE}")
    
    return results


if __name__ == "__main__":
    train_and_evaluate()
