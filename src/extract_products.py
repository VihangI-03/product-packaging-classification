"""Crop YOLO bounding boxes into 3 packaging category folders."""

from pathlib import Path
from PIL import Image

# Group the 9 dataset product names into our 3 target packaging categories
CLASS_TO_CATEGORY = {
    "JinRamen": "ramyeon_cups",
    "Jjapagheti": "ramyeon_cups",
    "SinRamen": "ramyeon_cups",
    "Cocacola": "beverages",
    "Powerade": "beverages",
    "sprite": "beverages",
    "Choco Heim": "snack_bags",
    "potatochip": "snack_bags",
    "saeukkang hot": "snack_bags",
}

# List of all 9 class names in the exact index order (0 to 8) from data/raw/data.yaml
RAW_CLASSES = [
    "Choco Heim",     # index 0
    "Cocacola",       # index 1
    "JinRamen",       # index 2
    "Jjapagheti",     # index 3
    "Powerade",       # index 4
    "SinRamen",       # index 5
    "potatochip",     # index 6
    "saeukkang hot",  # index 7
    "sprite",         # index 8
]

# The 3 final folders we want inside each split
CATEGORIES = ("ramyeon_cups", "beverages", "snack_bags")

# The 3 dataset splits downloaded from Roboflow
SPLITS = ("train", "valid", "test")


def yolo_to_pixels(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int):
    """Convert normalized YOLO box values (0.0 to 1.0) into pixel coordinates."""
    # Calculate left and top edges, clamping to 0 so we never go past the top/left border
    left = max(0, int((xc - w / 2) * img_w))
    top = max(0, int((yc - h / 2) * img_h))

    # Calculate right and bottom edges, clamping to image width/height so we stay inside the image
    right = min(img_w, int((xc + w / 2) * img_w))
    bottom = min(img_h, int((yc + h / 2) * img_h))

    return left, top, right, bottom


def find_image(images_dir: Path, stem: str):
    """Find the image file (without extension) that matches a .txt label filename."""
    # Check common image extensions one by one
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        img_path = images_dir / f"{stem}{ext}"
        if img_path.exists():
            return img_path
    return None  # Return None if no matching image was found


def extract_split(raw_dir: Path, out_dir: Path, split: str) -> dict:
    """Crop every labeled product box in one split ('train', 'valid', or 'test')."""
    images_dir = raw_dir / split / "images"  # Folder with full raw images
    labels_dir = raw_dir / split / "labels"  # Folder with YOLO .txt bounding box files
    counts = {cat: 0 for cat in CATEGORIES}  # Keep count of cropped images per category

    # Create output folders: data/extracted/<split>/<category>
    for cat in CATEGORIES:
        (out_dir / split / cat).mkdir(parents=True, exist_ok=True)

    # Loop through every .txt label file in alphabetical order
    for label_file in sorted(labels_dir.glob("*.txt")):
        # Find the image that belongs to this label file
        img_path = find_image(images_dir, label_file.stem)
        if img_path is None:
            continue  # Skip if no matching image exists

        # Open the image once and convert to RGB so JPEG saving always works cleanly
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            img_w, img_h = rgb.size  # Get actual pixel width and height of the image

            # Read each line (each line represents one detected object box)
            for idx, line in enumerate(label_file.read_text(encoding="utf-8").splitlines()):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue  # Skip blank or incomplete lines

                # First number is the class ID; convert safely via float() then int()
                class_id = int(float(parts[0]))
                if not (0 <= class_id < len(RAW_CLASSES)):
                    continue  # Skip if class ID is out of range

                # Look up raw class name, then map it to ramyeon_cups, beverages, or snack_bags
                category = CLASS_TO_CATEGORY.get(RAW_CLASSES[class_id])
                if category is None:
                    continue  # Skip if not mapped to one of our 3 target categories

                # Next 4 numbers are normalized center_x, center_y, width, height
                xc, yc, w, h = map(float, parts[1:5])
                left, top, right, bottom = yolo_to_pixels(xc, yc, w, h, img_w, img_h)

                # Skip empty or invalid boxes where width or height is <= 0 pixels
                if right <= left or bottom <= top:
                    continue

                # Crop the product box from the full image
                crop = rgb.crop((left, top, right, bottom))

                # Build unique filename using original image name + object index
                out_file = out_dir / split / category / f"{label_file.stem}_{idx}.jpg"
                crop.save(out_file, quality=95)
                counts[category] += 1  # Increment counter for this category

    return counts


def main():
    """Run crop extraction across train, valid, and test splits and print summary counts."""
    raw_dir = Path("data/raw")
    out_dir = Path("data/extracted")

    for split in SPLITS:
        counts = extract_split(raw_dir, out_dir, split)
        print(f"{split}: {counts}")


# Only run main() when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
