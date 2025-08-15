import pandas as pd
import yaml
import argparse
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb
import joblib

def load_config(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)

def read_dataset(file_path):
    """
    Reads a dataset and automatically detects whether it is comma, space, or tab-separated.
    Ensures proper column parsing.
    """
    try:
        # Try comma first
        df = pd.read_csv(file_path)
        if len(df.columns) == 1:
            # Fallback: whitespace
            df = pd.read_csv(file_path, sep=r"\s+")
    except Exception as e:
        raise RuntimeError(f"Error reading dataset: {e}")
    
    # Strip spaces from column names
    df.columns = df.columns.str.strip()
    return df

def main(config_path):
    config = load_config(config_path)

    # Paths
    raw_data_path = config["data"]["raw"]
    model_save_path = config["training"]["save_path"]

    # Load dataset
    df = read_dataset(raw_data_path)
    print("Loaded dataset with columns:", df.columns.tolist())

    # Ensure 'target' column exists
    if "target" not in df.columns:
        raise KeyError(f"'target' column not found in dataset. Found columns: {df.columns.tolist()}")

    # Split data
    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["training"]["test_size"],
        random_state=config["training"]["random_state"]
    )

    # Train model
    model_params = config["model"]["xgb"]
    model = xgb.XGBClassifier(**model_params)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Evaluation
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_proba))

    # Save model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(model, model_save_path)
    print(f"Saved model to {model_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
