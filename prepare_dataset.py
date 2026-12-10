
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import shutil
import random

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "dataset" / "split"

def main():
    if not RAW.exists():
        raise SystemExit("Dataset raw folder not found!")

    if OUT.exists():
        shutil.rmtree(OUT)

    random.seed(42)
    total = 0

    for folder in sorted(RAW.iterdir()):
        if not folder.is_dir():
            continue

        images = []

        for file in folder.rglob("*"):
            if not file.is_file():
                continue

            try:
                with Image.open(file) as img:
                    img.load()
                    images.append(img.convert("RGB").copy())
            except (UnidentifiedImageError, OSError, ValueError):
                print("Skipping invalid image:", file.name)

        random.shuffle(images)
        n = len(images)

        if n < 10:
            print(f"Skipping {folder.name}: only {n} valid images")
            continue

        test_count = max(1, round(n * 0.15))
        val_count = max(1, round(n * 0.15))
        train_count = n - test_count - val_count

        splits = {
            "train": images[:train_count],
            "val": images[train_count:train_count + val_count],
            "test": images[train_count + val_count:]
        }

        for split, split_images in splits.items():
            dest = OUT / split / folder.name
            dest.mkdir(parents=True, exist_ok=True)

            for i, img in enumerate(split_images):
                img.save(dest / f"{i:05d}.jpg", "JPEG", quality=95)

        total += n
        print(f"{folder.name}: {len(splits['train'])} train, "
              f"{len(splits['val'])} val, "
              f"{len(splits['test'])} test")

    print(f"\nSuccessfully prepared {total} images.")

if __name__ == "__main__":
    main()
