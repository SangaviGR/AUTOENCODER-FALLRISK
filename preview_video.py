# preview_video.py
import cv2
import os
from pathlib import Path

def preview_fall_video(video_path, sample_frames=10):
    """Preview frames from different parts of the video to find the fall"""
    print(f"🎬 Previewing: {video_path}")
    print("=" * 50)
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps
    
    print(f"📊 Video info:")
    print(f"   Total frames: {total_frames}")
    print(f"   FPS: {fps:.1f}")
    print(f"   Duration: {duration:.1f} seconds")
    
    # Sample frames from different parts
    sample_points = [0.1, 0.3, 0.5, 0.7, 0.9]  # 10%, 30%, 50%, etc.
    
    print(f"\n🔍 Sampling frames at different timestamps:")
    for point in sample_points:
        frame_num = int(total_frames * point)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            timestamp = frame_num / fps
            save_path = f"test/preview_{int(point*100)}percent.jpg"
            cv2.imwrite(save_path, frame)
            print(f"   {int(point*100)}% (frame {frame_num}, {timestamp:.1f}s) -> {save_path}")
    
    cap.release()
    
    print(f"\n💡 Check the preview images in the 'test' folder to see the fall moment")

# Preview the fall video
preview_fall_video("data/input_videos/test/fall_chute01_cam1.avi")