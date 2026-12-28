from pathlib import Path

# AI assisted - ChatGPT - 27 December 2026

dataset_path = Path("dataset/images")

classes = ["car", "rickshaw", "motorcycle", "other"]

extensions = {".jpg", ".jpeg", ".png"}

print("========== DATASET VERIFICATION ==========")

total = 0

for class_name in classes:
    folder = dataset_path / class_name

    images = [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    ]

    count = len(images)
    total += count

    print(f"{class_name}: {count} images")

print("------------------------------------------")
print(f"Total images: {total}")
print("==========================================")