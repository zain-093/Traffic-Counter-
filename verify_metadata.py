
import pandas as pd

# AI assisted - ChatGPT - 27 December 2026

df = pd.read_csv("dataset/metadata.csv")

print("Images per class:")
print(df["label"].value_counts())

print("\nTotal CSV records:", len(df))

print("\nDuplicate records:", df.duplicated(
    subset=["image_name", "label"]
).sum())
