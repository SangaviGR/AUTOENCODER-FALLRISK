import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.video_utils import load_video_frames
from src.cnn_autoencoder import CNNAutoencoder
import numpy as np

def train_cnn_autoencoder():
    frames = load_video_frames("data/input_videos/normal")
    frames = frames.reshape(-1, 1, 64, 64)  # CNN expects (batch, channel, H, W)

    frames_tensor = torch.tensor(frames, dtype=torch.float32)

    dataset = TensorDataset(frames_tensor, frames_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = CNNAutoencoder()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(20):
        total_loss = 0
        for x, y in loader:
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader)}")

    torch.save(model.state_dict(), "models/cnn_autoencoder.pth")
    print("✅ CNN Autoencoder saved!")

if __name__ == "__main__":
    train_cnn_autoencoder()
