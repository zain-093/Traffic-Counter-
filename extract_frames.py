
import cv2
from pathlib import Path

# AI assisted - ChatGPT - 26 December 2026

# Input video
video_path = Path("E:\\ASSIGMENT\\5th Semester\\machine Learning\\Final Project\\Traffic-Counter-\\dataset\\raw_videos\\Bus & Truck Traffic on Quetta Road _ Dera Ghazi Khan.mp4")

# Output folder
output_folder = Path("dataset/extracted_frames")
output_folder.mkdir(parents=True, exist_ok=True)

# Open video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Error: Cannot open video!")
    exit()

# Video information
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Extract one frame every 2 seconds
interval = int(fps * 2)

frame_number = 0
saved_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % interval == 0:

        filename = f"frame_{saved_count:04d}.jpg"

        save_path = output_folder / filename

        cv2.imwrite(str(save_path), frame)

        saved_count += 1

    frame_number += 1

cap.release()

print("\n========== EXTRACTION COMPLETE ==========")
print(f"Total video frames: {total_frames}")
print(f"Extracted images: {saved_count}")
print(f"Saved location: {output_folder}")
print("=========================================")
