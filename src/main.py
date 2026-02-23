import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))

from features import FeatureTransformer, make_pipeline
from models import get_models

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "DATA")
SUBMISSIONS_PATH = os.path.join(os.path.dirname(__file__), "..", "submissions")
os.makedirs(SUBMISSIONS_PATH, exist_ok=True)

def load_data():
    """Load all datasets."""
    print("Loading data...")
    
    train = pd.read_csv(os.path.join(DATA_PATH, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_PATH, "test.csv"))
    
    train["date"] = pd.to_datetime(train["date"])
    test["date"] = pd.to_datetime(test["date"])
    
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    
    return train, test


def cross_validate_models(X, y, models, n_splits=5):
    """
    Perform time series cross-validation.
    
    Args:
        X: Features
        y: Target
        models: Dictionary of model pipelines
        n_splits: Number of CV splits
        
    Returns:
        Dictionary with results per model
    """
    print(f"Cross-validating with {n_splits} splits...")
    tscv = TimeSeriesSplit(n_splits=n_splits)
    results = {}
    
    for name, pipe in models.items():
        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print('='*60)
        
        fold_scores = []
        
        for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            
            pipe.fit(X_tr, y_tr)

            preds = pipe.predict(X_val)

            rmse = np.sqrt(mean_squared_error(y_val, preds))
            fold_scores.append(rmse)
            
            print(f"  Fold {fold}: RMSE = {rmse:.4f}")
        
        avg_rmse = np.mean(fold_scores)
        std_rmse = np.std(fold_scores)
        
        print(f"Average RMSE: {avg_rmse:.4f} (±{std_rmse:.4f})")
        
        results[name] = {
            'fold_scores': fold_scores,
            'mean': avg_rmse,
            'std': std_rmse
        }
    
    return results


def train_and_submit(train_data, test_data, model_name='XGBoost'):
    """
    Train final model on all data and generate submission.
    
    Args:
        train_data: Training dataframe
        test_data: Test dataframe
        model_name: Name of model to use
    """
    print(f"\n{'='*60}")
    print(f"Training final {model_name} model on all data...")
    print('='*60)

    X = train_data.drop(columns=["sales", "id"])
    y = train_data["sales"]
    X_test = test_data.drop(columns=["id"])

    models = get_models()
    final_model = models[model_name]

    print("Training...")
    final_model.fit(X, y)
    print("Training complete!")

    print("Generating predictions...")
    test_preds = final_model.predict(X_test)

    submission = pd.DataFrame({
        "id": test_data["id"],
        "sales": test_preds
    })

    output_file = os.path.join(SUBMISSIONS_PATH, f"submission_{model_name.lower()}.csv")
    submission.to_csv(output_file, index=False)
    
    print(f"Submission saved to: {output_file}")
    print(f"Predictions summary:")
    print(f"Mean: ${test_preds.mean():,.2f}")
    print(f"Min: ${test_preds.min():,.2f}")
    print(f"Max: ${test_preds.max():,.2f}")


def main():
    """Main execution flow."""
    print("\n" + "="*60)
    print("RETAIL STORE SALES FORECASTING")
    print("="*60)

    train, test = load_data()

    train_sorted = train.sort_values("date")
    X = train_sorted.drop(columns=["sales", "id"])
    y = train_sorted["sales"]

    models = get_models()

    cv_results = cross_validate_models(X, y, models, n_splits=5)

    print("\n" + "="*60)
    print("CROSS-VALIDATION SUMMARY")
    print("="*60)
    for name, results in cv_results.items():
        print(f"{name:20s} | RMSE: {results['mean']:.4f} (±{results['std']:.4f})")

    best_model = min(cv_results.items(), key=lambda x: x[1]['mean'])[0]
    print(f"Best model: {best_model}")
    
    train_and_submit(train, test, model_name=best_model)
    
    print("\n" + "="*60)
    print("PROCESS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()