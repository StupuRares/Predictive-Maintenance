import pandas as pd
import matplotlib.pyplot as plt

# fisierul cu predicții (cel generat deja)
df = pd.read_csv("results/top_errors.csv")

# luam 9 exemple
df = df.head(9)

fig, axes = plt.subplots(3, 3, figsize=(10, 8))

for ax, (_, row) in zip(axes.flatten(), df.iterrows()):
    txt = (
        f"Sample {row['sample_index']}\n"
        f"True: {row['y_true']}\n"
        f"Pred: {row['y_pred']}\n"
        f"Conf: {row['confidence']:.3f}"
    )
    ax.text(0.5, 0.5, txt, ha="center", va="center", wrap=True)
    ax.set_axis_off()

plt.tight_layout()
plt.savefig("docs/screenshots/example_predictions.png", dpi=180)
plt.close()
