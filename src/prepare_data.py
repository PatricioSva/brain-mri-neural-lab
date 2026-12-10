
from pathlib import Path
from io import BytesIO
from collections import Counter
import csv

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


SOURCE = Path("data/raw/mri/figshare_hf")
DESTINATION = Path("data/processed/mri")

CLASS_NAMES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary",
}

FOLD_SPLITS = {
    1: "test",
    2: "train",
    3: "train",
    4: "train",
    5: "val",
}


def prepare_image(image_data):
    raw_bytes = image_data["bytes"]

    if not raw_bytes:
        raise ValueError("Imagem sem dados.")

    with Image.open(BytesIO(raw_bytes)) as image:
        pixels = np.asarray(image, dtype=np.float32)

    if pixels.ndim != 2:
        raise ValueError("Esperada imagem em escala de cinza.")

    lower, upper = np.percentile(pixels, [1, 99])

    if upper <= lower:
        raise ValueError("Imagem sem contraste suficiente.")

    pixels = np.clip(
        (pixels - lower) / (upper - lower),
        0,
        1
    )

    pixels = (pixels * 255).astype(np.uint8)

    image = Image.fromarray(pixels)
    image = image.resize(
        (64, 64),
        Image.Resampling.BILINEAR
    )

    return image


def main():
    parquet_files = sorted(SOURCE.rglob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            "Nenhum arquivo Parquet encontrado."
        )

    DESTINATION.mkdir(parents=True, exist_ok=True)

    records = []
    counts = Counter()
    patients = {
        "train": set(),
        "val": set(),
        "test": set()
    }
    seen_ids = set()

    for parquet_path in parquet_files:
        print(f"Processando: {parquet_path.name}")

        parquet = pq.ParquetFile(parquet_path)

        batches = parquet.iter_batches(
            batch_size=4,
            columns=[
                "id",
                "pid",
                "label_id",
                "fold",
                "image"
            ]
        )

        for batch in batches:
            for row in batch.to_pylist():
                image_id = str(row["id"])
                patient_id = str(row["pid"])
                label_id = int(row["label_id"])
                fold = int(row["fold"])

                if image_id in seen_ids:
                    raise ValueError("ID de imagem duplicado.")

                seen_ids.add(image_id)

                split = FOLD_SPLITS[fold]
                class_name = CLASS_NAMES[label_id]

                folder = DESTINATION / split / class_name
                folder.mkdir(parents=True, exist_ok=True)

                output_path = folder / f"{image_id}.png"

                image = prepare_image(row["image"])
                image.save(output_path)

                records.append({
                    "image_path": output_path.as_posix(),
                    "patient_id": patient_id,
                    "label": label_id - 1,
                    "class_name": class_name,
                    "split": split,
                    "fold": fold,
                })

                counts[split] += 1
                patients[split].add(patient_id)

    assert len(records) == 3064
    assert counts["train"] == 1879
    assert counts["val"] == 643
    assert counts["test"] == 542

    assert not (patients["train"] & patients["val"])
    assert not (patients["train"] & patients["test"])
    assert not (patients["val"] & patients["test"])

    csv_path = DESTINATION / "metadata.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nPREPARACAO CONCLUIDA")
    print("Treinamento:", counts["train"])
    print("Validacao:", counts["val"])
    print("Teste final:", counts["test"])
    print("Total:", len(records))
    print("Pacientes separados corretamente.")
    print("Metadados:", csv_path)


if __name__ == "__main__":
    main()
