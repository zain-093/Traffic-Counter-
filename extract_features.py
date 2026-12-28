import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.feature import hog

# AI assisted - ChatGPT - 27 December 2026
# AI assisted - Claude - 27 December 2026 (saving image names)

dataset_path = Path("dataset/images")
csv_path = Path("dataset/metadata.csv")
output_path = Path("features")

output_path.mkdir(parents=True, exist_ok=True)

image_size = (128, 128)

metadata = pd.read_csv(csv_path)

features = []
labels = []
names = []

print("========== HOG FEATURE EXTRACTION ==========")

for _, row in metadata.iterrows():

    image_path = dataset_path / row["label"] / row["image_name"]

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        continue

    image = cv2.resize(image, image_size)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    features.append(hog_features)
    labels.append(row["label"])
    names.append(row["image_name"])

X = np.array(features)
y = np.array(labels)

np.save(output_path / "X_features.npy", X)
np.save(output_path / "y_labels.npy", y)
np.save(output_path / "image_names.npy", np.array(names, dtype=str))

print("--------------------------------------------")
print(f"Total processed images: {len(X)}")
print(f"Feature shape: {X.shape}")
print("Features saved successfully!")
print("============================================")