
import cv2
from pathlib import Path
# AI assisted - ChatGPT - 26 December 2026
# Video file location
video_path = Path("E:\\ASSIGMENT\\5th Semester\\machine Learning\\Final Project\\Traffic-Counter-\\dataset\\raw_videos\\Traffic 2.mp4")
# Check whether the video exists
if not video_path.exists():
    print("ERROR: Video file not found!")
    print("Please check the video path and filename.")
    exit()
# Open video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("ERROR: Unable to open video.")
    exit()
# Extract video information
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration = total_frames / fps if fps > 0 else 0
# Display information
print("\n========== VIDEO INFORMATION ==========")
print(f"Filename: {video_path.name}")
print(f"FPS: {fps}")
print(f"Total Frames: {total_frames}")
print(f"Resolution: {width} x {height}")
print(f"Duration: {duration:.2f} seconds")
print(f"Duration: {duration / 60:.2f} minutes")
print("=======================================")
# Release video
cap.release()