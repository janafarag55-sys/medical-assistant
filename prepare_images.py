"""Save the X-rays used by the synthetic cases.   python prepare_images.py
It takes the FIRST test images of each class (we do not pick easy ones)."""
import json

from medmnist import PneumoniaMNIST

import config


def main():
    needed = {c["image"] for c in json.loads(config.CASES_JSON.read_text(encoding="utf-8")) if c["image"]}
    data = PneumoniaMNIST(split="test", download=True, size=224)
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    seen = {0: 0, 1: 0}
    for image, label in data:
        label = int(label[0])
        seen[label] += 1
        name = f"{['normal', 'pneumonia'][label]}_{seen[label]:02d}.png"
        if name in needed:
            image.save(config.IMAGES_DIR / name)
    print(f"Saved {len(needed)} images to {config.IMAGES_DIR}")


if __name__ == "__main__":
    main()
