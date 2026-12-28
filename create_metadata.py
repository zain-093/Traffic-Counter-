
import csv
from pathlib import Path

# AI assisted - ChatGPT - 27 December 2026

dataset_path = Path("dataset/images")
csv_path = Path("dataset/metadata.csv")

classes = ["car", "rickshaw", "motorcycle", "other"]
extensions = {".jpg", ".jpeg", ".png"}

csv_path.parent.mkdir(parents=True, exist_ok=True)

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "image_name",
        "label",
        "video_id",
        "clip_id",
        "recorded_at"
    ])

    for class_name in classes:
        folder = dataset_path / class_name

        for image_path in sorted(folder.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in extensions:
                writer.writerow([
                    image_path.name,
                    class_name,
                    "Pakistan_Traffic",
                    "online_compilation",
                    "unknown"
                ])

print("Metadata CSV created successfully!")
print(f"Saved at: {csv_path}")
