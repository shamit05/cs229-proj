import os
import numpy as np

def calculate_iou(list1, list2):
    """Calculate Intersection over Union (IoU) between two lists of numbers."""
    set1 = set(list1)
    set2 = set(list2)
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0.0

def load_numbers_from_file(file_path):
    """Load numbers from a comma-separated .txt file."""
    with open(file_path, 'r') as file:
        return list(map(int, file.read().strip().split(',')))

def main():
    # Get the current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load the reference file
    reference_file = os.path.join(current_dir, 'reference.txt')
    reference_numbers = load_numbers_from_file(reference_file)
    
    # Dictionary to store IoU values
    iou_values = {}
    
    # Iterate over all .txt files in the directory
    for filename in os.listdir(current_dir):
        if filename.endswith('.txt') and filename != 'reference.txt':
            file_path = os.path.join(current_dir, filename)
            numbers = load_numbers_from_file(file_path)
            iou = calculate_iou(reference_numbers, numbers)
            iou_values[filename] = iou
    
    # Sort files by IoU value in descending order and get top 10
    top_files = sorted(iou_values.items(), key=lambda x: x[1], reverse=True)[:10]
    
    # Print the top 10 files with highest IoU
    print("Top 10 files with highest IoU:")
    for filename, iou in top_files:
        print(f"{filename}: IoU = {iou:.4f}")

if __name__ == "__main__":
    main()
