
from pathlib import Path
import hashlib
import pandas as pd
import cv2

# AI assisted - ChatGPT - 28 December 2026

DATASET_DIR = Path("dataset/images")
CSV_PATH = Path("dataset/metadata.csv")

classes = ["car", "rickshaw", "motorcycle", "other"]
df = pd.read_csv(CSV_PATH)

missing_files = []
corrupted_files = []
invalid_labels = []
duplicate_images = {}
checked_hashes = {}

total_checked = 0

for _, row in df.iterrows():

    filename = str(row["image_name"])
    label = str(row["label"]).strip().lower()

    if label not in classes:
        invalid_labels.append(filename)
        continue

    image_path = DATASET_DIR / label / filename

    if not image_path.exists():
        missing_files.append(str(image_path))
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        corrupted_files.append(filename)
        continue

    total_checked += 1

    # Check exact duplicate image content
    with open(image_path, "rb") as file:
        image_hash = hashlib.md5(file.read()).hexdigest()

    if image_hash in checked_hashes:
        duplicate_images[filename] = checked_hashes[image_hash]
    else:
        checked_hashes[image_hash] = filename

print("\n========== DATASET QUALITY REPORT ==========")
print("CSV records:", len(df))
print("Valid images opened:", total_checked)
print("Missing files:", len(missing_files))
print("Corrupted images:", len(corrupted_files))
print("Invalid labels:", len(invalid_labels))
print("Duplicate image content:", len(duplicate_images))

print("\n========== FINAL STATUS ==========")

if not missing_files and not corrupted_files and not invalid_labels and not duplicate_images:
    print("Basic technical checks PASSED!")
else:
    print("Some issues need attention.")

print("============================================")
