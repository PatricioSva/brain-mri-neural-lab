
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam

from src.model import BrainMRICNN
from src.dataset import create_dataloaders


EPOCHS = 12
BATCH_SIZE = 8
LEARNING_RATE = 0.001
PATIENCE = 4
NUM_CLASSES = 3

MODEL_PATH = Path("models/brain_mri_cnn.pt")


def train_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total = 0

    for images, labels in loader:
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        n = labels.size(0)

        total_loss += loss.item() * n
        total_correct += (predictions == labels).sum().item()
        total += n

    return total_loss / total, total_correct / total


@torch.inference_mode()
def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total = 0

    confusion = [
        [0] * NUM_CLASSES
        for _ in range(NUM_CLASSES)
    ]

    for images, labels in loader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)
        n = labels.size(0)

        total_loss += loss.item() * n
        total += n

        for actual, predicted in zip(
            labels.tolist(),
            predictions.tolist()
        ):
            confusion[actual][predicted] += 1

    correct = sum(
        confusion[i][i]
        for i in range(NUM_CLASSES)
    )

    accuracy = correct / total

    f1_scores = []

    for i in range(NUM_CLASSES):
        tp = confusion[i][i]
        actual = sum(confusion[i])

        predicted = sum(
            confusion[j][i]
            for j in range(NUM_CLASSES)
        )

        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0

        if precision + recall:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )
        else:
            f1 = 0.0

        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / NUM_CLASSES

    meningioma_total = sum(confusion[0])
    meningioma_recall = (
        confusion[0][0] / meningioma_total
        if meningioma_total else 0.0
    )

    return (
        total_loss / total,
        accuracy,
        macro_f1,
        meningioma_recall,
    )


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=BATCH_SIZE
    )

    counts = Counter(
        int(record["label"])
        for record in train_loader.dataset.records
    )

    class_counts = torch.tensor(
        [counts[i] for i in range(NUM_CLASSES)],
        dtype=torch.float32
    )

    if (class_counts == 0).any():
        raise ValueError(
            "Uma das classes nao possui imagens de treino."
        )

    class_weights = (
        class_counts.sum()
        / (NUM_CLASSES * class_counts)
    )

    model = BrainMRICNN(num_classes=NUM_CLASSES)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    print("\nBRAIN MRI NEURAL LAB")
    print("TREINAMENTO V0.2")
    print("Imagens por classe:", class_counts.tolist())
    print("Pesos por classe:", class_weights.tolist())
    print("-" * 45, flush=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        (
            val_loss,
            val_acc,
            macro_f1,
            meningioma_recall,
        ) = validate(
            model,
            val_loader,
            criterion
        )

        print(f"\nEPOCA {epoch}/{EPOCHS}")
        print(f"Treino Loss: {train_loss:.4f}")
        print(f"Treino Accuracy: {train_acc:.2%}")
        print(f"Validacao Loss: {val_loss:.4f}")
        print(f"Validacao Accuracy: {val_acc:.2%}")
        print(f"Macro F1: {macro_f1:.2%}")
        print(
            "Recall Meningioma:",
            f"{meningioma_recall:.2%}"
        )

        if macro_f1 > best_macro_f1 + 1e-6:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": val_acc,
                    "validation_macro_f1": macro_f1,
                    "class_names": [
                        "meningioma",
                        "glioma",
                        "pituitary"
                    ],
                },
                MODEL_PATH
            )

            print("Melhor modelo atualizado!")
        else:
            epochs_without_improvement += 1

        print("-" * 45, flush=True)

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping ativado.")
            break

    print("\nTREINAMENTO CONCLUIDO")
    print("Melhor epoca:", best_epoch)
    print(f"Melhor Macro F1: {best_macro_f1:.2%}")
    print("Modelo salvo em:", MODEL_PATH)


if __name__ == "__main__":
    main()
