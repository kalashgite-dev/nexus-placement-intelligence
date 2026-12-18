"""Build the cohort database, train the models, and save evaluation artifacts.

Usage:
    python train.py
"""

from __future__ import annotations

from src.database import init_database
from src.model import train_and_save


def main() -> None:
    print("NEXUS · Placement Intelligence — training pipeline")
    print("-" * 56)
    init_database(force=True)
    print("[data] Seeded students and refreshed data/students.csv")
    bundle = train_and_save(verbose=True)
    test = bundle["metrics"]["test"]
    print("-" * 56)
    print(
        f"Ready: {bundle['selected_model']} | ROC-AUC {test['roc_auc']:.3f} | "
        f"F1 {test['f1']:.3f} | Accuracy {test['accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
