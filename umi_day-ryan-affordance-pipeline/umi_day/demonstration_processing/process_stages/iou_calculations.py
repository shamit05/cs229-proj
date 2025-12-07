import os
import glob

def load_numbers_from_file(file_path):
    """Loads comma-separated numbers from a file and returns them as a set of strings."""
    with open(file_path, 'r') as f:
        content = f.read()
        numbers = content.strip().split(',')
        return set(number.strip() for number in numbers if number.strip())

def compute_iou(set1, set2):
    """Computes Intersection over Union between two sets."""
    intersection = set1 & set2
    union = set1 | set2
    if not union:
        return 0.0
    return len(intersection) / len(union)

def main(reference_file, folder_path):
    ref_set = load_numbers_from_file(reference_file)
    iou_results = []

    for file_path in glob.glob(os.path.join(folder_path, '*.txt')):
        other_set = load_numbers_from_file(file_path)
        iou = compute_iou(ref_set, other_set)
        iou_results.append((file_path, iou))

    # Sort by IoU in descending order
    iou_results.sort(key=lambda x: x[1], reverse=True)

    print("Top 10 files by IoU:")
    for file_path, iou in iou_results[:10]:
        print(f"{os.path.basename(file_path)}: IoU = {iou:.4f}")

if __name__ == "__main__":
    reference_file = "./ground_truth.txt"
    folder_path = "../../../../DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-58-17.646Z_92726_jack-object-manipulation-demonstrations_demonstration"
    main(reference_file, folder_path)
