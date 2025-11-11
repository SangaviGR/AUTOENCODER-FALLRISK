# analyze_fall_videos.py
import cv2
from pathlib import Path

def analyze_fall_videos():
    """Analyze multiple fall videos to understand their structure"""
    print("📊 ANALYZING FALL VIDEO STRUCTURE")
    print("=" * 50)
    
    fall_videos = list(Path("data/input_videos/test").glob("fall_chute*.avi"))[:5]
    
    for video_path in fall_videos:
        print(f"\n🎬 Analyzing: {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps
        
        print(f"   Frames: {total_frames}, FPS: {fps:.1f}, Duration: {duration:.1f}s")
        
        # Sample beginning, middle, and end
        sample_points = [0, total_frames//4, total_frames//2, 3*total_frames//4, total_frames-1]
        
        for frame_num in sample_points:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if ret:
                timestamp = frame_num / fps
                # Save sample frame
                save_name = f"test/{video_path.stem}_frame{frame_num}.jpg"
                cv2.imwrite(save_name, frame)
                print(f"      Frame {frame_num} ({timestamp:.1f}s) -> {save_name}")
        
        cap.release()

analyze_fall_videos()