"""
05_predictor.py — Test on unseen data and classify single records
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate',
    'dst_host_srv_serror_rate',
    'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate',
    'label',
    'difficulty'
]

TEXT_COLS = ['protocol_type', 'service', 'flag']
DROP_COLS = ['label', 'num_outbound_cmds']

TRAIN_PATH = "../resources/KDDTrain+.txt"
TEST_PATH = "../resources/KDDTest+.txt"
MODEL_PATH = "nids_model.pkl"

NORMAL_DEMO = "0,tcp,ftp_data,SF,491,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0,0,0,0,1,0,0,150,25,0.17,0.03,0.17,0,0,0,0.05,0,normal,20"

ATTACK_DEMO = "0,tcp,private,REJ,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,121,19,0,0,1,1,0.16,0.06,0,255,19,0.07,0.07,0,0,0,0,1,1,neptune,21"

print("NORMAL:", len(NORMAL_DEMO.split(",")))
print("ATTACK:", len(ATTACK_DEMO.split(",")))
def build_preprocessor():
    """Fit LabelEncoders on training data."""
    if not os.path.exists(TRAIN_PATH):
        print(f"Error: {TRAIN_PATH} not found.")
        sys.exit(1)

    train = pd.read_csv(TRAIN_PATH, sep="\t", names=COLUMNS)

    encoders = {}

    for col in TEXT_COLS:
        le = LabelEncoder()
        le.fit(train[col])
        encoders[col] = le

    return encoders


def preprocess_record(record_df, encoders):
    """Convert raw records into model input."""
    df = record_df.copy()

    for col in TEXT_COLS:
        df[col] = encoders[col].transform(df[col])

    df = df.drop(columns=DROP_COLS, errors="ignore")

    expected_cols = [c for c in COLUMNS if c not in DROP_COLS]

    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[expected_cols]

    return df


def test_on_unseen_data(model, encoders):
    """Evaluate model on NSL-KDD test set."""

    if not os.path.exists(TEST_PATH):
        print(f"Warning: {TEST_PATH} not found.")
        return

    print("Loading unseen test data (KDDTest+) ...")

    test_df = pd.read_csv(TEST_PATH, sep="\t", names=COLUMNS)

    test_df = test_df[test_df["service"] != "Attack4"]

    print(f"Loaded {len(test_df):,} records")

    y_true = (test_df["label"] != "normal").astype(int)

    X_test = preprocess_record(test_df, encoders)

    y_pred = model.predict(X_test)

    accuracy = (y_pred == y_true).mean()
    print(f"\nAccuracy on unseen data: {accuracy*100:.2f}%")
    print(f"Correct: {(y_pred == y_true).sum():,} / {len(y_true):,}")

    print("\nFirst 10 predictions:")
    print(f"{'Actual':<10} {'Predicted':<10} {'Result':<10}")
    print("-" * 32)

    for i in range(min(10, len(y_true))):
        actual = "Attack" if y_true.iloc[i] else "Normal"
        predicted = "Attack" if y_pred[i] else "Normal"
        result = "OK" if actual == predicted else "MISMATCH"

        print(f"{actual:<10} {predicted:<10} {result:<10}")


def classify_single_record(model, encoders):
    """Interactive single-record predictor."""

    print("\n" + "=" * 56)
    print("SINGLE RECORD PREDICTOR")
    print("=" * 56)
    print("Paste a 43-field comma-separated traffic record.")
    print("Press Enter to use the demo NORMAL record.\n")

    user_input = input("Record: ").strip()

    record_str = user_input if user_input else NORMAL_DEMO

    if not user_input:
        print(f"Using demo record: {record_str[:70]}...")

    parts = record_str.split(",")

    if len(parts) != 43:
        print(f"Error: expected 43 fields, got {len(parts)}")
        return

    record_df = pd.DataFrame([parts], columns=COLUMNS)

    X = preprocess_record(record_df, encoders)

    pred = model.predict(X)[0]

    proba = model.predict_proba(X)[0]

    label = "NORMAL" if pred == 0 else "ATTACK"

    print(f"\nPrediction : {label}")
    print(
        f"Confidence : Normal = {proba[0]*100:.1f}% | Attack = {proba[1]*100:.1f}%"
    )

    print("\n--- Demo ATTACK record ---")

    attack_df = pd.DataFrame(
        [ATTACK_DEMO.split(",")],
        columns=COLUMNS
    )

    X_attack = preprocess_record(attack_df, encoders)

    attack_pred = model.predict(X_attack)[0]

    attack_proba = model.predict_proba(X_attack)[0]
    attack_label = "NORMAL" if attack_pred == 0 else "ATTACK"

    print(f"Prediction : {attack_label}")
    print(
        f"Confidence : Normal = {attack_proba[0]*100:.1f}% | Attack = {attack_proba[1]*100:.1f}%"
    )


if __name__ == "__main__":

    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found.")
        print("Run 03_train_model.py first.")
        sys.exit(1)

    print("Loading model ...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded")

    print("Building preprocessor from training data ...")

    encoders = build_preprocessor()

    print("Preprocessor ready")

    print("\n" + "=" * 56)
    print("PART 1: UNSEEN DATA EVALUATION")

    test_on_unseen_data(model, encoders)

    print("\n" + "=" * 56)
    print("PART 2: SINGLE RECORD PREDICTOR")

    classify_single_record(model, encoders)

    print("\nDone.")