# prepare_fall_dataset.py
import os
import shutil
from pathlib import Path
import cv2

def organize_fall_dataset():
    """Organize the Multiple Cameras Fall Dataset"""
    
    base_path = Path("datasets")
    fall_source = base_path / "fall_dataset"  # Adjust to your folder name
    output_path = Path("data/input_videos")
    
    # Create directories
    (output_path / "test").mkdir(parents=True, exist_ok=True)
    
    print("Organizing fall dataset...")
    
    # Process each fall scenario
    fall_count = 0
    for fall_dir in fall_source.iterdir():
        if fall_dir.is_dir() and "chute" in fall_dir.name:
            print(f"Processing {fall_dir.name}...")
            
            # Process all cameras from cam1 to cam8
            for cam_num in range(1, 9):
                cam_file = fall_dir / f"cam{cam_num}.avi"
                
                if cam_file.exists():
                    # Copy fall video to test directory
                    output_file = output_path / "test" / f"fall_{fall_dir.name}_cam{cam_num}.avi"
                    shutil.copy2(cam_file, output_file)
                    fall_count += 1
                    
                    # Also convert to mp4 if needed
                    try:
                        mp4_output = output_path / "test" / f"fall_{fall_dir.name}_cam{cam_num}.mp4"
                        convert_avi_to_mp4(str(output_file), str(mp4_output))
                        print(f"  Converted: {mp4_output.name}")
                    except Exception as e:
                        print(f"  Conversion failed for {cam_file.name}: {e}")
                else:
                    print(f"  Camera {cam_num} not found in {fall_dir.name}")
    
    print(f"Total fall videos processed: {fall_count}")

def convert_avi_to_mp4(input_path, output_path):
    """Convert AVI to MP4 format"""
    cap = cv2.VideoCapture(input_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create MP4 writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
    
    cap.release()
    out.release()

if __name__ == "__main__":
    import numpy as np
    
    # Organize the actual fall videos
    organize_fall_dataset()
    
    print("\nDataset preparation complete!")
    print("Fall test videos: data/input_videos/test/")