def read_numbers(file_path):
    """Read numbers from a file, supporting both line-separated and comma-separated values."""
    numbers = set()
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            for part in parts:
                if part.strip():
                    numbers.add(float(part.strip()))
    return numbers


def compute_set_metrics(ground_truth, predictions):
    true_positives = ground_truth & predictions  # intersection
    false_positives = predictions - ground_truth
    false_negatives = ground_truth - predictions

    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    accuracy = precision  # Since we're only evaluating predicted values
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0

    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'IoU': iou,
        'TP': tp,
        'FP': fp,
        'FN': fn
    }

# === Replace these with your actual file paths ===
ground_truth_file = './59-44_ground_truth.txt'
#predictions_file = '../../../../DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-58-17.646Z_92726_jack-object-manipulation-demonstrations_demonstration/gripper_closed_frames_indices_drop_threshold_0.002_flat_epsilon_0.002_window_size_30.txt'
#predictions_file = '../../../../DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-46-25.070Z_38649_jack-object-manipulation-demonstrations_demonstration/gripper_closed_frames_indices_drop_threshold_0.002_flat_epsilon_0.002_window_size_30.txt'
#predictions_file = '../../../../DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-57-03.131Z_95187_jack-object-manipulation-demonstrations_demonstration/gripper_closed_frames_indices_drop_threshold_0.002_flat_epsilon_0.002_window_size_30.txt'
#predictions_file = '../../../../DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-59-13.040Z_29395_jack-object-manipulation-demonstrations_demonstration/gripper_closed_frames_indices_drop_threshold_0.002_flat_epsilon_0.002_window_size_30.txt'
predictions_file = '../../../../DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-59-44.682Z_33591_jack-object-manipulation-demonstrations_demonstration/gripper_closed_frames_indices_drop_threshold_0.002_flat_epsilon_0.002_window_size_30.txt'
# Read files
ground_truth = read_numbers(ground_truth_file)
predictions = read_numbers(predictions_file)

# Compute metrics
metrics = compute_set_metrics(ground_truth, predictions)

# Display results
for metric, value in metrics.items():
    if isinstance(value, float):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")
