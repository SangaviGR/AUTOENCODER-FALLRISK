# autoencoder_train_fixed.py
import joblib
import os
from pathlib import Path
from src.autoencoder import train_autoencoder

def main():
    # Define paths - now includes ALL normal activities
    normal_videos_path = 'data/input_videos/normal'
    model_save_path = 'models/enhanced_autoencoder_model.pkl'
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    print("🔍 Checking activity videos...")
    
    # Find ALL videos in all activity subfolders
    activity_folders = ['walking', 'sitting', 'standing', 'squatting', 'pushing', 'stretching']
    all_videos = []
    
    for activity in activity_folders:
        activity_path = Path(normal_videos_path) / activity
        if activity_path.exists():
            videos = list(activity_path.glob("*.mp4"))
            all_videos.extend(videos)
            print(f" {activity}: {len(videos)} videos")
        else:
            print(f"  {activity}: folder not found")
    
    if not all_videos:
        print(f" No training videos found in {normal_videos_path}")
        print("Please run: python create_all_activities_videos.py")
        return
    
    print(f"\ Found {len(all_videos)} total videos across {len(activity_folders)} activities")
    print("Training on: Walking, Sitting, Standing, Squatting, Pushing, Stretching")
    
    print("\ Starting enhanced autoencoder training...")
    print("This will learn multiple normal activity patterns.")
    
    try:
        # Train the autoencoder on ALL normal activities
        autoencoder = train_autoencoder(normal_videos_path, model_save_path, max_frames_per_video=30)
        print(f" Enhanced training completed! Model saved to: {model_save_path}")
        
        # Test loading the model
        print("🔍 Testing model loading...")
        loaded_model = joblib.load(model_save_path)
        print(" Model loaded successfully!")
        
    except Exception as e:
        print(f" Training failed: {e}")
        print("\n Troubleshooting steps:")
        print("1. Check if all videos are readable MP4 files")
        print("2. Make sure OpenCV can read the video files")
        print("3. Check the autoencoder implementation in src/autoencoder.py")

if __name__ == "__main__":
    main()