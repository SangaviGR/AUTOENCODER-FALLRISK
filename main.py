# main_improved.py
import argparse
import os
import cv2
import numpy as np
import joblib
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Enhanced Fall Detection with Multi-Activity Training')
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--threshold', type=float, default=0.015, help='Anomaly detection threshold')  # Increased threshold
    parser.add_argument('--model', type=str, default='models/enhanced_autoencoder_model.pkl', help='Path to model')
    
    args = parser.parse_args()
    
    print(f"🎯 Enhanced Fall Detection (Multi-Activity Training)")
    print(f"📹 Video: {args.video}")
    print(f"⚡ Threshold: {args.threshold}")
    print(f"🤖 Model: {args.model}")
    print("=" * 60)
    
    # Check files
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        return
        
    if not os.path.exists(args.model):
        print(f"❌ Model not found: {args.model}")
        print("Please train the enhanced model first: python autoencoder_train_fixed.py")
        return
    
    # Load model
    print("📥 Loading enhanced autoencoder model...")
    autoencoder = joblib.load(args.model)
    
    # Process video - store frames with highest errors
    print("🔍 Analyzing video frames...")
    cap = cv2.VideoCapture(str(args.video))
    
    top_anomalies = []  # Store (frame_number, error, frame) for top anomalies
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_errors = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Keep original frame for saving
        original_frame = frame.copy()
        
        # Preprocess frame for model
        processed_frame = cv2.resize(frame, (64, 64))
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
        processed_frame = processed_frame.astype(np.float32) / 255.0
        frame_flat = processed_frame.reshape(1, -1)
        
        # Get reconstruction error
        reconstructed = autoencoder.predict(frame_flat)
        error = np.mean((frame_flat - reconstructed) ** 2)
        video_errors.append(error)
        
        # Store top anomalies (keep only top 10 by error)
        if error > args.threshold:
            top_anomalies.append((frame_count, error, original_frame))
            # Keep only top 10 highest errors
            top_anomalies.sort(key=lambda x: x[1], reverse=True)
            if len(top_anomalies) > 10:
                top_anomalies = top_anomalies[:10]
        
        frame_count += 1
        
        # Progress indicator
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"📊 Progress: {frame_count}/{total_frames} frames ({progress:.1f}%)")
    
    cap.release()
    
    # Results with enhanced analysis
    print("=" * 60)
    print("📊 ENHANCED ANALYSIS RESULTS:")
    print(f"   Total frames processed: {frame_count}")
    print(f"   Anomalous frames found: {len(top_anomalies)}")
    print(f"   Detection threshold: {args.threshold}")
    
    if video_errors:
        avg_error = np.mean(video_errors)
        max_error = np.max(video_errors)
        print(f"   Average reconstruction error: {avg_error:.6f}")
        print(f"   Maximum reconstruction error: {max_error:.6f}")
    
    if top_anomalies:
        # Save the frame with HIGHEST error (most likely the fall)
        best_frame_num, best_error, best_frame = top_anomalies[0]
        
        print(f"\n🚨 ANOMALY DETECTED!")
        print(f"   📈 Total anomalous frames: {len(top_anomalies)}")
        print(f"   💥 Highest error frame: {best_frame_num} (error: {best_error:.6f})")
        print(f"   📊 Anomaly percentage: {(len(top_anomalies)/frame_count)*100:.1f}%")
        
        # Save the best anomaly frame
        cv2.imwrite("test/anomaly_moment.jpg", best_frame)
        print(f"📸 Saved anomaly moment (frame {best_frame_num}) to: test/anomaly_moment.jpg")
        
        # Also save top 3 frames for comparison
        for i, (frame_num, error, frame) in enumerate(top_anomalies[:3]):
            cv2.imwrite(f"test/top_anomaly_{i+1}.jpg", frame)
            print(f"   Frame {frame_num}: error = {error:.6f}")
        
        print(f"\n🔍 The anomaly likely occurred around frame {best_frame_num}")
        
    else:
        print(f"\n✅ NORMAL ACTIVITY DETECTED")
        print(f"   All reconstruction errors below threshold")
        if video_errors:
            print(f"   Average normal activity error: {np.mean(video_errors):.6f}")

if __name__ == "__main__":
    main()