#!/usr/bin/env python3
"""
Test script to process just a few demonstration videos first.
"""

import os
import sys
from batch_process_demonstrations import find_demonstration_folders, process_demonstration

def test_batch_processing():
    """Test batch processing on first 3 demonstration folders."""
    base_path = "/store/real/datasets/huy_jack_ryan/2025-07-28"
    output_base_path = "/local/real/jgoler/processed_demonstrations"
    
    print(f"Looking for demonstration folders in: {base_path}")
    print(f"Output will be saved to: {output_base_path}")
    
    # Find all demonstration folders
    demonstration_folders = find_demonstration_folders(base_path)
    print(f"Found {len(demonstration_folders)} demonstration folders")
    
    if not demonstration_folders:
        print("No demonstration folders found!")
        return
    
    # Test on first 3 demonstrations
    test_folders = demonstration_folders[:3]
    print(f"Testing on first {len(test_folders)} demonstrations:")
    for folder in test_folders:
        print(f"  - {folder}")
    
    # Process each test demonstration
    successful = 0
    failed = 0
    
    for i, demo_folder in enumerate(test_folders, 1):
        print(f"\nProgress: {i}/{len(test_folders)}")
        
        if process_demonstration(demo_folder, base_path, output_base_path):
            successful += 1
        else:
            failed += 1
    
    print(f"\n{'='*80}")
    print(f"Test batch processing completed!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total: {len(test_folders)}")
    print(f"{'='*80}")

if __name__ == "__main__":
    test_batch_processing()

