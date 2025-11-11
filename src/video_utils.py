# src/video_utils.py (UPDATED)
import os
import cv2
import numpy as np
from pathlib import Path

def load_video_frames(video_folder, max_frames_per_video=30, target_size=(64, 64)):
    """
    Load frames from ALL videos in ALL activity subfolders
    
    Args:
        video_folder: Root folder containing activity subfolders
        max_frames_per_video: Maximum frames to load from each video
        target_size: Target resolution for frames
    
    Returns:
        numpy array of shape (num_frames, height, width)
    """
    # Find all activity subfolders
    activity_folders = []
    for item in Path(video_folder).iterdir():
        if item.is_dir():
            activity_folders.append(item)
    
    all_frames = []
    total_videos = 0
    
    print(f"📂 Searching in {len(activity_folders)} activity folders...")
    
    for activity_folder in activity_folders:
        activity_name = activity_folder.name
        video_paths = list(activity_folder.glob("*.mp4"))
        
        if video_paths:
            print(f"   {activity_name}: {len(video_paths)} videos")
        
        for video_path in video_paths:
            #print(f"      Processing: {video_path.name}")
            
            cap = cv2.VideoCapture(str(video_path))
            video_frames = []
            
            while len(video_frames) < max_frames_per_video:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Preprocess frame
                frame = cv2.resize(frame, target_size)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = frame.astype(np.float32) / 255.0
                
                video_frames.append(frame)
            
            cap.release()
            
            if video_frames:
                all_frames.extend(video_frames)
                total_videos += 1
    
    if not all_frames:
        raise ValueError(f"No frames loaded from {video_folder}!")
    
    X_train = np.array(all_frames)
    print(f"✅ Loaded {X_train.shape[0]} frames from {total_videos} videos")
    print(f"   Frame dimensions: {X_train.shape[1:]}")
    
    return X_train