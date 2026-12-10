
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import BrainMRIDataset, CLASS_NAMES
from src.model import BrainMRICNN


MODEL_PATH = Path("models/brain_mri_cnn.pt")
RESULTS_DIR = Path("results")
NUM_CLASSES = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )
    args = parser.parse_args()

    torch.set_num_threads(2)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = BrainMRICNN(num_classes=NUM_CLASSES)
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    dataset = BrainMRIDataset(args.split)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    confusion = [
        [0] * NUM_CLASSES
        for _ in range(NUM_CLASSES)
    ]

    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)

            for actual, predicted in zip(
                labels.tolist(),
                predictions.tolist(),
            ):
                confusion[actual][predicted] += 1

    total = sum(sum(row) for row in confusion)
    correct = sum(
        confusion[i][i]
        for i in range(NUM_CLASSES)
    )

    accuracy = correct / total
    class_results = []
    f1_scores = []

    print("\nBRAIN MRI NEURAL LAB")
    print(f"AVALIACAO: {args.split.upper()}")
    print("=" * 45)

    for i, name in enumerate(CLASS_NAMES):
        tp = confusion[i][i]
        actual = sum(confusion[i])
        predicted = sum(
            confusion[j][i]
            for j in range(NUM_CLASSES)
        )

        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        f1_scores.append(f1)

        class_results.append({
            "class": name,
            "support": actual,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

        print(f"\n{name}")
        print(f"  Imagens: {actual}")
        print(f"  Precision: {precision:.2%}")
        print(f"  Recall: {recall:.2%}")
        print(f"  F1-score: {f1:.2%}")

    macro_f1 = sum(f1_scores) / NUM_CLASSES
    majority_baseline = max(
        sum(row) for row in confusion
    ) / total

    print("\n" + "=" * 45)
    print(f"Imagens avaliadas: {total}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.2%}")
    print(f"Baseline majoritaria: {majority_baseline:.2%}")

    print("\nMATRIZ DE CONFUSAO")
    print("Linhas = classe real")
    print("Colunas = classe prevista")

    for row in confusion:
        print(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "split": args.split,
        "checkpoint_epoch": checkpoint["epoch"],
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "majority_baseline": round(
            majority_baseline, 4
        ),
        "classes": class_results,
        "confusion_matrix": confusion,
    }

    json_path = (
        RESULTS_DIR / f"{args.split}_metrics.json"
    )

    csv_path = (
        RESULTS_DIR / f"{args.split}_confusion_matrix.csv"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Real / Prevista"] + CLASS_NAMES
        )

        for name, row in zip(CLASS_NAMES, confusion):
            writer.writerow([name] + row)

    print("\nRelatorios salvos em results/")
    print("AVALIACAO CONCLUIDA")


if __name__ == "__main__":
    main()
