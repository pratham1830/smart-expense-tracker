import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


class ExpenseCategorizer:
    """ML Model Pipeline for classifying transaction descriptions into expense categories."""

    def __init__(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words='english')),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        self.is_trained = False
        self.accuracy = 0.0

    def train(self, df: pd.DataFrame) -> dict:
        """Trains the ML model on transaction descriptions and categories."""
        X = df['Description'].astype(str)
        y = df['Category']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.pipeline.fit(X_train, y_train)
        y_pred = self.pipeline.predict(X_test)

        self.accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        self.is_trained = True

        return {
            "accuracy": self.accuracy,
            "report": report
        }

    def predict(self, descriptions: list) -> list:
        """Predicts expense categories for a list of transaction descriptions."""
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Train or load a model first.")
        
        predictions = self.pipeline.predict(descriptions)
        probabilities = self.pipeline.predict_proba(descriptions)
        classes = self.pipeline.classes_

        results = []
        for pred, prob_vector in zip(predictions, probabilities):
            max_prob = float(np.max(prob_vector))
            results.append({
                "category": pred,
                "confidence": round(max_prob * 100, 2)
            })

        return results

    def save_model(self, filepath: str = "models/categorizer_model.pkl"):
        """Saves the trained pipeline to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.pipeline, filepath)
        print(f"💾 Model saved successfully to '{filepath}'.")

    def load_model(self, filepath: str = "models/categorizer_model.pkl") -> bool:
        """Loads a trained pipeline from disk."""
        if os.path.exists(filepath):
            self.pipeline = joblib.load(filepath)
            self.is_trained = True
            print(f"✅ Model loaded successfully from '{filepath}'.")
            return True
        return False


class BudgetForecaster:
    """Forecasts upcoming month expenses based on historical spending data."""

    @staticmethod
    def forecast_next_month(df: pd.DataFrame) -> dict:
        """Calculates historical averages and projected spending for the next month."""
        df_copy = df.copy()
        df_copy['Date'] = pd.to_datetime(df_copy['Date'])
        df_copy['YearMonth'] = df_copy['Date'].dt.to_period('M')

        # Group by Month and Category
        monthly_category = df_copy.groupby(['YearMonth', 'Category'])['Amount'].sum().reset_index()
        monthly_total = df_copy.groupby('YearMonth')['Amount'].sum().reset_index()

        # Calculate average monthly spend per category
        num_months = monthly_total['YearMonth'].nunique()
        if num_months == 0:
            return {"total_forecast": 0.0, "category_forecast": {}}

        category_avg = df_copy.groupby('Category')['Amount'].sum() / max(num_months, 1)
        total_forecast = float(category_avg.sum())

        return {
            "total_forecast": round(total_forecast, 2),
            "category_forecast": category_avg.round(2).to_dict(),
            "monthly_history": monthly_total
        }


if __name__ == "__main__":
    # Self-test script execution
    data_path = "data/sample_expenses.csv"
    if os.path.exists(data_path):
        df_expenses = pd.read_csv(data_path)
        categorizer = ExpenseCategorizer()
        metrics = categorizer.train(df_expenses)
        print(f"🎯 Model Accuracy: {metrics['accuracy'] * 100:.2f}%")
        categorizer.save_model("models/categorizer_model.pkl")
        
        # Test prediction
        test_samples = ["Starbucks Iced Latte", "Chevron Gas Station", "Netflix Monthly"]
        preds = categorizer.predict(test_samples)
        for text, pred in zip(test_samples, preds):
            print(f"Input: '{text}' -> Predicted: {pred['category']} ({pred['confidence']}% confidence)")
