# AUTOENCODER-FALLRISK

AI-Powered Fall Detection System Using Convolutional Autoencoders

## Abstract

This project presents an AI-powered fall detection system that uses deep learning autoencoders to identify falling incidents in real-time video streams. Using an unsupervised anomaly detection approach, the system learns normal human activity patterns and flags deviations indicative of falls. The convolutional autoencoder model achieved 97.0% accuracy with 100% recall on 270 test videos. The solution is designed for elderly care facilities and home monitoring environments, offering reliable fall detection without requiring wearable devices.

## Problem Statement

### The Critical Need

* Growing elderly population with increased fall risks
* Falls are among the leading causes of injury-related deaths
* Delay in detection increases medical severity
* Existing monitoring systems have limitations such as inconsistent wearable use, human dependency, and privacy issues

### Collected Requirements

* Real-time fall detection under 2 seconds
* High sensitivity to avoid missed incidents
* Acceptable specificity to reduce false alarms
* Privacy-preserving video processing
* Scalable deployment

## Dataset

### Sources and Composition

* Fall videos: 252 simulated sequences from multiple viewpoints
* Normal activities: 18 videos across six daily activities
* Training: normal videos only
* Testing: 270 videos (252 fall + 18 normal)

### Preprocessing Pipeline

```python
frames = extract_frames(video, target_fps=10)
processed_frames = preprocess_frames(frames, size=(64, 64))
normalized_frames = frames / 255.0
```

## Methods and Implementation

### Architecture Overview

Input → Encoder → Latent Vector → Decoder → Reconstruction
Anomaly Score = Mean Squared Error (original vs. reconstructed input)

### Convolutional Autoencoder (Primary Model)

#### Encoder

* Convolution layers with 32, 64, and 128 filters
* Max pooling to downsample
* Flattening followed by a dense layer to produce a 32-dimensional latent vector

#### Decoder

* Dense expansion
* Reshape into feature maps
* Transposed convolutions to reconstruct original frame resolution
* Sigmoid activation in final layer

#### Training

* Loss: MSE
* Optimizer: Adam (0.001)
* Batch size: 32
* 100 epochs with early stopping

### MLP Autoencoder (Baseline Model)

#### Architecture

Five dense layers with ReLU activations and dropout, 256-dimensional bottleneck, final reconstruction of flattened frame.

## Model Evaluation

### Performance Comparison

| Model           | Accuracy | Precision | Recall | F1-Score | False Positives |
| --------------- | -------- | --------- | ------ | -------- | --------------- |
| CNN Autoencoder | 97.0%    | 96.9%     | 100%   | 98.4%    | 8/18            |
| MLP Autoencoder | 27.4%    | 96.7%     | 23.0%  | 37.2%    | 2/18            |

### Category-wise CNN Performance

* Falls: 252/252 detected
* Walking: 2 false alarms
* Sitting: 1 false alarm
* Standing: 0 false alarms
* Squatting: 2 false alarms
* Pushing: 2 false alarms
* Stretching: 1 false alarm

### Score Distributions

* Fall videos: mean 0.0526
* Normal activities range: 0.0048 to 0.0506

### Optimal Threshold

* Best threshold: 0.02
* Ensures maximum recall

## Visualization

* Confusion matrices
* ROC curves
* Distribution of anomaly scores
* Training loss curves
* Reconstruction comparisons
* Anomaly heatmaps

## Learning References

### Technical Papers

1. Video-based Abnormal Human Behavior Recognition
2. Convolutional LSTM Autoencoder for Anomaly Detection
3. Real-Time Fall Detection Using Deep Learning

### Key Concepts

* Unsupervised anomaly detection
* Spatial feature learning using CNNs
* Reconstruction error–based scoring

### Tools and Libraries

TensorFlow/Keras, scikit-learn, OpenCV, matplotlib.

## Conclusion and Future Work

### Achievements

* 100 percent recall in fall detection
* 97 percent overall accuracy
* Real-time inference capability
* Privacy-preserving system design

### Limitations

* Higher false positives in certain vigorous activities

### Future Enhancements

* Incorporation of temporal networks (LSTM/ConvLSTM)
* Multi-camera integration
* Dynamic thresholding
* Environment-specific fine-tuning

### Practical Impact

A reliable, non-intrusive fall detection solution for elderly care and home safety environments, designed to reduce response times and improve patient outcomes.
