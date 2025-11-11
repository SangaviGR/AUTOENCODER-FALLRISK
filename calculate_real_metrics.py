# test_all_videos.py
import os
import cv2
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

def test_all_videos():
    """Test enhanced model with ALL available videos and calculate real metrics"""
    
    print("🧪 COMPREHENSIVE VIDEO TESTING")
    print("=" * 60)
    
    # Check if enhanced model exists
    model_path = "models/enhanced_autoencoder_model.pkl"
    if not os.path.exists(model_path):
        print("❌ Enhanced model not found!")
        print("💡 Please train first: python autoencoder_train_fixed.py")
        return
    
    # Load model
    print("📥 Loading enhanced autoencoder model...")
    autoencoder = joblib.load(model_path)
    
    # Define test categories
    test_categories = {
        'fall': 'data/input_videos/test',
        'walking': 'data/input_videos/normal/walking',
        'sitting': 'data/input_videos/normal/sitting',
        'standing': 'data/input_videos/normal/standing',
        'squatting': 'data/input_videos/normal/squatting',
        'pushing': 'data/input_videos/normal/pushing',
        'stretching': 'data/input_videos/normal/stretching'
    }
    
    results = {}
    threshold = 0.02  # Use the enhanced threshold
    
    print(f"🎯 Testing with threshold: {threshold}")
    print()
    
    # Test each category
    for category, folder_path in test_categories.items():
        if not os.path.exists(folder_path):
            print(f"⚠️  {category.capitalize()} folder not found: {folder_path}")
            continue
            
        video_files = list(Path(folder_path).glob("*.mp4")) + list(Path(folder_path).glob("*.avi"))
        
        if not video_files:
            print(f"⚠️  No videos found in {category}")
            continue
            
        print(f"🔍 Testing {category.upper()} videos:")
        category_results = []
        
        for video_path in video_files:
            print(f"   Processing: {video_path.name}...", end=" ")
            
            try:
                # Process video
                cap = cv2.VideoCapture(str(video_path))
                max_errors = []
                frame_count = 0
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Preprocess frame
                    processed = cv2.resize(frame, (64, 64))
                    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
                    processed = processed.astype(np.float32) / 255.0
                    frame_flat = processed.reshape(1, -1)
                    
                    # Get reconstruction error
                    reconstructed = autoencoder.predict(frame_flat)
                    error = np.mean((frame_flat - reconstructed) ** 2)
                    max_errors.append(error)
                    
                    frame_count += 1
                
                cap.release()
                
                # Determine if anomaly detected
                avg_error = np.mean(max_errors) if max_errors else 0
                max_error = np.max(max_errors) if max_errors else 0
                anomaly_detected = avg_error > threshold
                
                category_results.append({
                    'video': video_path.name,
                    'anomaly_detected': anomaly_detected,
                    'avg_error': avg_error,
                    'max_error': max_error,
                    'frames': frame_count,
                    'all_errors': max_errors  # Store all frame errors for analysis
                })
                
                status = "🚨 ANOMALY" if anomaly_detected else "✅ NORMAL"
                print(f"{status} (avg: {avg_error:.6f})")
                
            except Exception as e:
                print(f"❌ ERROR: {e}")
                continue
        
        results[category] = category_results
        print(f"   ✅ Processed {len(category_results)} {category} videos")
        print()
    
    # Calculate comprehensive metrics and plot graphs
    calculate_comprehensive_metrics(results, threshold)

def calculate_comprehensive_metrics(results, threshold):
    """Calculate detailed performance metrics from test results and plot graphs"""
    
    print("📊 COMPREHENSIVE PERFORMANCE METRICS")
    print("=" * 60)
    
    # Prepare data for plotting
    y_true = []
    y_pred = []
    y_scores = []
    category_errors = {}
    
    # Confusion matrix calculations
    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0
    
    # Category-wise analysis
    print("🎯 CATEGORY-WISE RESULTS:")
    print("-" * 40)
    
    for category, videos in results.items():
        if not videos:
            continue
            
        total_videos = len(videos)
        anomalies_detected = sum(1 for v in videos if v['anomaly_detected'])
        
        # Collect data for plots
        category_errors[category] = [v['avg_error'] for v in videos]
        
        for video in videos:
            # True label: 1 for fall, 0 for normal
            true_label = 1 if category == 'fall' else 0
            pred_label = 1 if video['anomaly_detected'] else 0
            
            y_true.append(true_label)
            y_pred.append(pred_label)
            y_scores.append(video['avg_error'])
        
        if category == 'fall':
            # For fall videos, anomaly detected = True Positive
            true_positives += anomalies_detected
            false_negatives += (total_videos - anomalies_detected)
            status = "✅ GOOD" if anomalies_detected == total_videos else "⚠️  CHECK"
            print(f"   {category.upper():<12} | {anomalies_detected:2d}/{total_videos:2d} detected | {status}")
        else:
            # For normal videos, anomaly detected = False Positive
            false_positives += anomalies_detected
            true_negatives += (total_videos - anomalies_detected)
            fp_rate = (anomalies_detected / total_videos) * 100
            status = "✅ GOOD" if anomalies_detected == 0 else f"⚠️  {fp_rate:.1f}% FP"
            print(f"   {category.upper():<12} | {anomalies_detected:2d}/{total_videos:2d} false alarms | {status}")
    
    print()
    
    # Overall metrics
    total_tested = sum(len(videos) for videos in results.values())
    total_fall_videos = len(results.get('fall', []))
    total_normal_videos = total_tested - total_fall_videos
    
    print("📈 OVERALL PERFORMANCE:")
    print("-" * 30)
    print(f"   Total videos tested: {total_tested}")
    print(f"   Fall videos: {total_fall_videos}")
    print(f"   Normal videos: {total_normal_videos}")
    print()
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 1.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 1.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (true_positives + true_negatives) / total_tested if total_tested > 0 else 0
    false_positive_rate = false_positives / total_normal_videos if total_normal_videos > 0 else 0
    
    print("🎯 PERFORMANCE METRICS:")
    print("-" * 25)
    print(f"   Precision:    {precision:.3f} ({true_positives}/{true_positives + false_positives})")
    print(f"   Recall:       {recall:.3f} ({true_positives}/{true_positives + false_negatives})")
    print(f"   F1-Score:     {f1_score:.3f}")
    print(f"   Accuracy:     {accuracy:.3f} ({(true_positives + true_negatives)}/{total_tested})")
    print(f"   False Positive Rate: {false_positive_rate:.3f}")
    print()
    
    # Error analysis
    print("📊 ERROR ANALYSIS:")
    print("-" * 20)
    
    for category, videos in results.items():
        if videos:
            avg_errors = [v['avg_error'] for v in videos]
            min_error = min(avg_errors)
            max_error = max(avg_errors)
            mean_error = np.mean(avg_errors)
            print(f"   {category.upper():<12} | Min: {min_error:.6f} | Max: {max_error:.6f} | Mean: {mean_error:.6f}")
    
    print()
    
    # Generate all plots
    generate_plots(y_true, y_pred, y_scores, category_errors, threshold, results)
    
    # Recommendations
    print("💡 RECOMMENDATIONS:")
    if false_positives > 0:
        print("   ⚠️  Some normal activities are being flagged as anomalies")
        print("   💡 Consider: Increasing threshold or adding more training data")
    else:
        print("   ✅ Excellent! No false positives detected")
    
    if false_negatives > 0:
        print("   ⚠️  Some falls were not detected")
        print("   💡 Consider: Lowering threshold or reviewing fall data")
    else:
        print("   ✅ Excellent! All falls detected")
    
    print()
    print("🎉 TESTING COMPLETE!")

def generate_plots(y_true, y_pred, y_scores, category_errors, threshold, results):
    """Generate comprehensive performance plots"""
    
    print("📈 GENERATING PERFORMANCE PLOTS...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a 2x3 subplot grid
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Fall Detection System Performance Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0],
                xticklabels=['Normal', 'Fall'], yticklabels=['Normal', 'Fall'])
    axes[0,0].set_title('Confusion Matrix')
    axes[0,0].set_xlabel('Predicted')
    axes[0,0].set_ylabel('Actual')
    
    # Plot 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0,1].set_xlim([0.0, 1.0])
    axes[0,1].set_ylim([0.0, 1.05])
    axes[0,1].set_xlabel('False Positive Rate')
    axes[0,1].set_ylabel('True Positive Rate')
    axes[0,1].set_title('Receiver Operating Characteristic (ROC) Curve')
    axes[0,1].legend(loc="lower right")
    axes[0,1].grid(True)
    
    # Plot 3: Error Distribution by Category
    categories = list(category_errors.keys())
    error_data = [category_errors[cat] for cat in categories]
    
    box_plot = axes[0,2].boxplot(error_data, labels=categories, patch_artist=True)
    # Color boxes
    colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink', 'lightgray', 'orange']
    for patch, color in zip(box_plot['boxes'], colors[:len(categories)]):
        patch.set_facecolor(color)
    
    axes[0,2].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
    axes[0,2].set_title('Reconstruction Error Distribution by Activity')
    axes[0,2].set_ylabel('Average Reconstruction Error')
    axes[0,2].tick_params(axis='x', rotation=45)
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # Plot 4: Performance Metrics Bar Chart
    metrics = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
    precision = cm[1,1] / (cm[1,1] + cm[0,1]) if (cm[1,1] + cm[0,1]) > 0 else 0
    recall = cm[1,1] / (cm[1,1] + cm[1,0]) if (cm[1,1] + cm[1,0]) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (cm[0,0] + cm[1,1]) / np.sum(cm)
    
    metric_values = [precision, recall, f1, accuracy]
    bars = axes[1,0].bar(metrics, metric_values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
    axes[1,0].set_ylim(0, 1)
    axes[1,0].set_title('Performance Metrics')
    axes[1,0].set_ylabel('Score')
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                      f'{value:.3f}', ha='center', va='bottom')
    
    # Plot 5: Detection Results by Category
    categories_detection = []
    detection_rates = []
    for category, videos in results.items():
        if videos:
            categories_detection.append(category)
            if category == 'fall':
                # Detection rate for falls
                detected = sum(1 for v in videos if v['anomaly_detected'])
                detection_rates.append(detected / len(videos))
            else:
                # Correct rejection rate for normal activities
                correct = sum(1 for v in videos if not v['anomaly_detected'])
                detection_rates.append(correct / len(videos))
    
    colors_detection = ['red' if cat == 'fall' else 'green' for cat in categories_detection]
    bars_detection = axes[1,1].bar(categories_detection, detection_rates, color=colors_detection, alpha=0.7)
    axes[1,1].set_ylim(0, 1)
    axes[1,1].set_title('Detection Rate by Activity Type')
    axes[1,1].set_ylabel('Detection Rate')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars_detection, detection_rates):
        axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                      f'{value:.3f}', ha='center', va='bottom')
    
    # Plot 6: Error Threshold Analysis
    thresholds = np.linspace(0.001, 0.05, 50)
    fpr_list = []
    tpr_list = []
    
    for thresh in thresholds:
        y_pred_thresh = [1 if score > thresh else 0 for score in y_scores]
        cm_thresh = confusion_matrix(y_true, y_pred_thresh)
        
        if cm_thresh.shape == (2, 2):
            tpr = cm_thresh[1,1] / (cm_thresh[1,1] + cm_thresh[1,0]) if (cm_thresh[1,1] + cm_thresh[1,0]) > 0 else 0
            fpr = cm_thresh[0,1] / (cm_thresh[0,1] + cm_thresh[0,0]) if (cm_thresh[0,1] + cm_thresh[0,0]) > 0 else 0
            tpr_list.append(tpr)
            fpr_list.append(fpr)
    
    axes[1,2].plot(thresholds[:len(tpr_list)], tpr_list, 'b-', label='True Positive Rate', linewidth=2)
    axes[1,2].plot(thresholds[:len(fpr_list)], fpr_list, 'r-', label='False Positive Rate', linewidth=2)
    axes[1,2].axvline(x=threshold, color='k', linestyle='--', label=f'Current Threshold ({threshold})')
    axes[1,2].set_xlabel('Threshold')
    axes[1,2].set_ylabel('Rate')
    axes[1,2].set_title('Threshold Analysis')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('performance_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig('performance_analysis.pdf', bbox_inches='tight')
    plt.show()
    
    print("✅ Plots saved as 'performance_analysis.png' and 'performance_analysis.pdf'")

if __name__ == "__main__":
    test_all_videos()