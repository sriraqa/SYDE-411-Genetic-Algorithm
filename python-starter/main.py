"""Entry point for a NumPy, scikit-learn, and Matplotlib project."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


OUTPUT_DIR = Path(__file__).parent / "output"


def main() -> None:
    """Save a blank plot as a starting point for your own data."""
    x = np.array([], dtype=float)
    y = np.array([], dtype=float)

    # Example scikit-learn starting point once you have features and labels:
    # X_train, X_test, y_train, y_test = train_test_split(
    #     features, labels, test_size=0.2, random_state=42
    # )

    _, ax = plt.subplots()
    ax.set(title="Your plot", xlabel="X", ylabel="Y")
    ax.grid(True, alpha=0.3)

    # Replace the empty arrays with your data to populate the plot.
    ax.plot(x, y, label="Series")
    ax.legend()

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "plot.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
