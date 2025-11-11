# src/autoencoder.py (UPDATED)
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from src.video_utils import load_video_frames

def train_autoencoder(input_folder_path, save_path, max_frames_per_video=30):
    """Train an autoencoder on multiple activity video frames"""
    print(" Starting enhanced autoencoder training...")
    print("Learning patterns from multiple normal activities...")
    
    # Load video frames from ALL activity folders
    frames = load_video_frames(input_folder_path, max_frames_per_video)
    
    print(f" Training Data Summary:")
    print(f"   Raw frames shape: {frames.shape}")
    
    # Check the shape and handle accordingly
    if len(frames.shape) == 3:  # (num_frames, height, width)
        num_frames, height, width = frames.shape
        # Flatten each frame into 1D array
        X_train = frames.reshape(num_frames, -1)
    else:
        # If it's already flattened or different shape
        X_train = frames
    
    print(f"   Training data shape: {X_train.shape}")
    print(f"   Total training samples: {X_train.shape[0]}")
    
    # Create and train the autoencoder model
    print(" Training MLP autoencoder...")
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(512, 256, 128, 256, 512),  # Larger architecture for more patterns
        activation='relu', 
        random_state=42, 
        max_iter=150,  # More iterations for complex patterns
        early_stopping=True, 
        verbose=True,
        learning_rate_init=0.001
    )
    
    autoencoder.fit(X_train, X_train)
    
    # Calculate reconstruction error
    train_reconstruction = autoencoder.predict(X_train)
    mse = np.mean((X_train - train_reconstruction) ** 2)
    print(f" Training reconstruction MSE: {mse:.6f}")

    # Save the trained autoencoder model
    joblib.dump(autoencoder, save_path)
    print(f" Model saved to: {save_path}")

    return autoencoder