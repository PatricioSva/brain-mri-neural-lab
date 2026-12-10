from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/mri/figshare_hf"
PROCESSED = ROOT / "data/processed/mri/val"
DESTINATION = ROOT / "data/display/mri/val"


def main():
    wanted = {}

    for category in ("meningioma", "glioma", "pituitary"):
        for path in sorted((PROCESSED / category).glob("*.png"))[:20]:
            wanted[path.stem] = category

    if not wanted:
        raise SystemExit("No validation examples found. Prepare the dataset first.")

    saved = set()

    for parquet_path in sorted(RAW.rglob("*.parquet")):
        parquet = pq.ParquetFile(parquet_path)

        for batch in parquet.iter_batches(batch_size=4, columns=["id", "image"]):
            for row in batch.to_pylist():
                image_id = str(row["id"])
                if image_id not in wanted:
                    continue

                with Image.open(BytesIO(row["image"]["bytes"])) as image:
                    pixels = np.asarray(image, dtype=np.float32)

                lower, upper = np.percentile(pixels, [1, 99])
                if upper <= lower:
                    raise ValueError(f"Image {image_id} has insufficient contrast.")

                pixels = np.clip((pixels - lower) / (upper - lower), 0, 1)
                image = Image.fromarray((pixels * 255).astype(np.uint8))

                output = DESTINATION / wanted[image_id] / f"{image_id}.png"
                output.parent.mkdir(parents=True, exist_ok=True)
                image.save(output)
                saved.add(image_id)

    missing = set(wanted) - saved
    print(f"Images generated: {len(saved)} of {len(wanted)}")
    if missing:
        raise SystemExit(f"Missing image IDs: {', '.join(sorted(missing))}")


if __name__ == "__main__":
    main()
