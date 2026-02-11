import numpy as np
import pandas as pd
import tensorflow as tf

MODEL_PATH = "models/trained_model_optimized.h5"

# adaptează dacă ai alte fișiere
X_TEST_PATH = "data/test/X_test.csv"
Y_TEST_PATH = "data/test/y_test.csv"

OUTPUT_PATH = "results/top_errors.csv"


def main():
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Loading test data...")
    X_test = pd.read_csv(X_TEST_PATH).values
    y_test = pd.read_csv(Y_TEST_PATH).values.squeeze()

    print("Running inference...")
    probs = model.predict(X_test, verbose=0)

    y_pred = np.argmax(probs, axis=1)
    confidence = probs.max(axis=1)

    print("Finding wrong predictions...")
    wrong_idx = np.where(y_pred != y_test)[0]

    rows = []
    for idx in wrong_idx:
        rows.append({
            "sample_index": int(idx),
            "y_true": int(y_test[idx]),
            "y_pred": int(y_pred[idx]),
            "confidence": float(confidence[idx])
        })

    df = pd.DataFrame(rows)

    # cele mai "sigur greșite" primele
    df = df.sort_values("confidence", ascending=False)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(df)} errors → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
