
import sys
from pathlib import Path

import torch
import pandas as pd
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.preprocessing.mri_dataset import MRIDataset
from ai_engine.models.mri_classifier import create_model


CSV_PATH = BASE_DIR / "reports" / "dataset_split.csv"

CHECKPOINT_PATH = (
    BASE_DIR / "reports" /
    "checkpoints" / "best_mri_classifier.pth"
)

REPORT_DIR = BASE_DIR / "reports" / "evaluation"

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


def main():

    torch.set_num_threads(4)
    device = torch.device("cpu")

    print("\n===== NEUROTRACE MODEL EVALUATION =====")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Load untouched test dataset
    test_dataset = MRIDataset(CSV_PATH, "test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    print("Testing images:", len(test_dataset))

    # Load trained model
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model = create_model(
        num_classes=4,
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Best training epoch:", checkpoint["epoch"])
    print(
        "Best validation accuracy:",
        f"{checkpoint['best_val_accuracy'] * 100:.2f}%"
    )

    actual_labels = []
    predicted_labels = []

    # Evaluate
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            actual_labels.extend(labels.numpy())
            predicted_labels.extend(predictions.cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3]
    )

    print("\n===== TEST RESULTS =====")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\n===== CLASSIFICATION REPORT =====")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\n===== CONFUSION MATRIX =====")
    print(matrix)

    # Save results
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "classification_report.csv"
    )

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        REPORT_DIR / "confusion_matrix.csv"
    )

    print("\nEvaluation files saved in:", REPORT_DIR)
    print("\n===== EVALUATION COMPLETED =====")


if __name__ == "__main__":
    main()
