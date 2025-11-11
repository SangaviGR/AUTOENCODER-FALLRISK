# test_all_videos_cnn.py

import os
import cv2
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.cnn_autoencoder import CNNAutoencoder


# ---------------------------
# ✅ Load CNN Autoencoder
# ---------------------------
def load_cnn_model(model_path):
    model = CNNAutoencoder()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    print(f"✅ Loaded CNN Autoencoder from {model_path}")
    return model


# ---------------------------
# ✅ Preprocess single frame
# ---------------------------
def preprocess_frame(frame):
    frame = cv2.resize(frame, (64, 64))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame = frame.astype(np.float32) / 255.0
    frame = frame.reshape(1, 1, 64, 64)
    return torch.tensor(frame, dtype=torch.float32)


# ---------------------------
# ✅ Test a single video
# ---------------------------
def process_video(video_path, model):
    cap = cv2.VideoCapture(str(video_path))
    errors = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        x = preprocess_frame(frame)
        with torch.no_grad():
            y = model(x)

        mse = torch.mean((x - y) ** 2).item()
        errors.append(mse)
        frame_count += 1

    cap.release()

    avg_error = np.mean(errors) if errors else 0.0
    max_error = np.max(errors) if errors else 0.0

    return avg_error, max_error, frame_count, errors


# ---------------------------
# ✅ Main Testing Function
# ---------------------------
def test_all_videos_cnn():
    print("🧪 COMPREHENSIVE CNN MODEL VIDEO TESTING")
    print("=" * 60)

    model_path = "models/cnn_autoencoder.pth"
    if not os.path.exists(model_path):
        print("❌ CNN Autoencoder model not found!")
        return

    model = load_cnn_model(model_path)

    test_categories = {
        'fall': 'data/input_videos/test',
        'walking': 'data/input_videos/normal/walking',
        'sitting': 'data/input_videos/normal/sitting',
        'standing': 'data/input_videos/normal/standing',
        'squatting': 'data/input_videos/normal/squatting',
        'pushing': 'data/input_videos/normal/pushing',
        'stretching': 'data/input_videos/normal/stretching'
    }

    threshold = 0.02
    results = {}

    print(f"\n🎯 Using Threshold: {threshold}\n")

    for category, folder_path in test_categories.items():
        if not os.path.exists(folder_path):
            print(f"⚠️  {category} folder missing!")
            continue

        videos = list(Path(folder_path).glob("*.mp4")) + list(Path(folder_path).glob("*.avi"))
        if not videos:
            print(f"⚠️  No videos found for {category}")
            continue

        print(f"\n🔍 Testing {category.upper()} videos:")
        category_results = []

        for video_path in videos:
            print(f"   Processing {video_path.name}...", end=" ")

            avg_error, max_error, frame_count, all_errors = process_video(video_path, model)
            anomaly = avg_error > threshold
            status = "🚨 ANOMALY" if anomaly else "✅ NORMAL"
            print(f"{status} (avg={avg_error:.6f})")

            category_results.append({
                "video": video_path.name,
                "avg_error": avg_error,
                "max_error": max_error,
                "frames": frame_count,
                "anomaly_detected": anomaly,
                "all_errors": all_errors
            })

        results[category] = category_results
        print(f"✅ Completed {category}")

    calculate_comprehensive_metrics(results, threshold)


# ---------------------------
# ✅ Metrics + Plots (EXACT MATCH)
# ---------------------------
def calculate_comprehensive_metrics(results, threshold):

    print("\n📊 COMPREHENSIVE PERFORMANCE METRICS")
    print("=" * 60)

    y_true = []
    y_pred = []
    y_scores = []
    category_errors = {}

    tp = fp = tn = fn = 0

    print("\n🎯 CATEGORY-WISE RESULTS\n" + "-" * 40)

    for category, videos in results.items():
        if not videos:
            continue

        category_errors[category] = [v["avg_error"] for v in videos]

        anomalies = sum(1 for v in videos if v["anomaly_detected"])
        total = len(videos)

        for v in videos:
            true_label = 1 if category == "fall" else 0
            pred_label = 1 if v["anomaly_detected"] else 0

            y_true.append(true_label)
            y_pred.append(pred_label)
            y_scores.append(v["avg_error"])

        if category == "fall":
            tp += anomalies
            fn += (total - anomalies)
            print(f"{category:<12} | {anomalies}/{total} fall detected")
        else:
            fp += anomalies
            tn += (total - anomalies)
            print(f"{category:<12} | {anomalies}/{total} false alarms")

    total_videos = len(y_true)
    accuracy = (tp + tn) / total_videos if total_videos else 0
    precision = tp / (tp + fp) if (tp + fp) else 1
    recall = tp / (tp + fn) if (tp + fn) else 1
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    print("\n📈 OVERALL PERFORMANCE")
    print("-" * 30)
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")

    generate_plots(y_true, y_pred, y_scores, category_errors, threshold, results)

    print("\n✅ TESTING COMPLETE ✅\n")


# ---------------------------
# ✅ Graph Generation (MATCHING ORIGINAL)
# ---------------------------
def generate_plots(y_true, y_pred, y_scores, category_errors, threshold, results):

    print("\n📈 GENERATING PLOTS...")

    plt.style.use("default")
    sns.set_palette("husl")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("CNN Autoencoder Performance Analysis", fontsize=16, fontweight="bold")

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 0],
                xticklabels=["Normal", "Fall"], yticklabels=["Normal", "Fall"])
    axes[0, 0].set_title("Confusion Matrix")

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    axes[0, 1].plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.3f}")
    axes[0, 1].plot([0, 1], [0, 1], "--")
    axes[0, 1].set_title("ROC Curve")
    axes[0, 1].legend()

    # 3. Error Distribution Boxplot
    labels = list(category_errors.keys())
    data = [category_errors[k] for k in labels]
    axes[0, 2].boxplot(data, labels=labels)
    axes[0, 2].axhline(threshold, color="r", linestyle="--")
    axes[0, 2].set_title("Reconstruction Error Distribution")

    # 4. Performance Metrics Bar Chart
    precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) else 0
    recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    accuracy = (cm[0,0] + cm[1,1]) / np.sum(cm)

    bars = axes[1, 0].bar(["Precision", "Recall", "F1", "Accuracy"],
                          [precision, recall, f1, accuracy])
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title("Performance Metrics")

    # 5. Detection Rate by Category
    detection_categories = []
    detection_rates = []

    for category, videos in results.items():
        if videos:
            detection_categories.append(category)
            if category == "fall":
                detection_rates.append(sum(1 for v in videos if v["anomaly_detected"]) / len(videos))
            else:
                detection_rates.append(sum(1 for v in videos if not v["anomaly_detected"]) / len(videos))

    axes[1, 1].bar(detection_categories, detection_rates, color="green")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title("Detection Rate by Category")

    # 6. Threshold Sweep
    thresholds = np.linspace(0.001, 0.05, 50)
    fpr_list, tpr_list = [], []

    for t in thresholds:
        preds = [1 if s > t else 0 for s in y_scores]
        cm_t = confusion_matrix(y_true, preds)
        if cm_t.shape == (2,2):
            tpr_list.append(cm_t[1,1] / (cm_t[1,1] + cm_t[1,0]) if (cm_t[1,1] + cm_t[1,0]) else 0)
            fpr_list.append(cm_t[0,1] / (cm_t[0,1] + cm_t[0,0]) if (cm_t[0,1] + cm_t[0,0]) else 0)

    axes[1, 2].plot(thresholds, tpr_list, label="TPR")
    axes[1, 2].plot(thresholds, fpr_list, label="FPR")
    axes[1, 2].axvline(threshold, color="k", linestyle="--")
    axes[1, 2].legend()
    axes[1, 2].set_title("Threshold Analysis")

    # Save
    plt.tight_layout()
    plt.savefig("cnn_performance_analysis.png", dpi=300)
    plt.savefig("cnn_performance_analysis.pdf")

    plt.show()
    print("✅ Plots saved as cnn_performance_analysis.*")


# Run
if __name__ == "__main__":
    test_all_videos_cnn()
