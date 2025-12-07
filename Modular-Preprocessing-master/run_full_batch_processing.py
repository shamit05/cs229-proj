#!/usr/bin/env python3
"""
Full batch processing script for all demonstration videos.
This will process all 141 demonstration folders and may take several hours.

Usage:
    python run_full_batch_processing.py [--background]
    
    --background: Run in background with nohup (optional)
"""

import os
import sys
import time
import argparse
import subprocess
from datetime import datetime
from batch_process_demonstrations import find_demonstration_folders, process_demonstration

def run_full_batch_processing():
    """Run batch processing on all demonstration folders."""
    base_path = "/store/real/datasets/huy_jack_ryan/2025-07-28"
    output_base_path = "/local/real/jgoler/processed_demonstrations"
    
    print(f"Starting full batch processing at {datetime.now()}")
    print(f"Looking for demonstration folders in: {base_path}")
    print(f"Output will be saved to: {output_base_path}")
    
    # Find all demonstration folders
    demonstration_folders = find_demonstration_folders(base_path)
    print(f"Found {len(demonstration_folders)} demonstration folders")
    
    if not demonstration_folders:
        print("No demonstration folders found!")
        return
    
    # Create a log file to track progress
    log_file = f"/local/real/jgoler/processed_demonstrations/batch_processing_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    os.makedirs(output_base_path, exist_ok=True)
    
    with open(log_file, 'w') as f:
        f.write(f"Batch processing started at {datetime.now()}\n")
        f.write(f"Total demonstrations to process: {len(demonstration_folders)}\n")
        f.write("="*80 + "\n")
    
    # Process each demonstration
    successful = 0
    failed = 0
    start_time = time.time()
    
    for i, demo_folder in enumerate(demonstration_folders, 1):
        print(f"\nProgress: {i}/{len(demonstration_folders)} ({i/len(demonstration_folders)*100:.1f}%)")
        
        # Log progress
        with open(log_file, 'a') as f:
            f.write(f"\n[{datetime.now()}] Processing {i}/{len(demonstration_folders)}: {demo_folder}\n")
        
        try:
            if process_demonstration(demo_folder, base_path, output_base_path):
                successful += 1
                print(f"✓ Successfully processed {demo_folder}")
                with open(log_file, 'a') as f:
                    f.write(f"  ✓ SUCCESS\n")
            else:
                failed += 1
                print(f"✗ Failed to process {demo_folder}")
                with open(log_file, 'a') as f:
                    f.write(f"  ✗ FAILED\n")
        except Exception as e:
            failed += 1
            print(f"✗ Error processing {demo_folder}: {str(e)}")
            with open(log_file, 'a') as f:
                f.write(f"  ✗ ERROR: {str(e)}\n")
        
        # Calculate estimated time remaining
        elapsed_time = time.time() - start_time
        if i > 0:
            avg_time_per_demo = elapsed_time / i
            remaining_demos = len(demonstration_folders) - i
            estimated_remaining_time = avg_time_per_demo * remaining_demos
            print(f"Estimated time remaining: {estimated_remaining_time/60:.1f} minutes")
    
    # Final summary
    total_time = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"Full batch processing completed at {datetime.now()}")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total: {len(demonstration_folders)}")
    print(f"Success rate: {successful/len(demonstration_folders)*100:.1f}%")
    print(f"{'='*80}")
    
    # Log final summary
    with open(log_file, 'a') as f:
        f.write(f"\n{'='*80}\n")
        f.write(f"Batch processing completed at {datetime.now()}\n")
        f.write(f"Total time: {total_time/3600:.2f} hours\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Total: {len(demonstration_folders)}\n")
        f.write(f"Success rate: {successful/len(demonstration_folders)*100:.1f}%\n")
        f.write(f"{'='*80}\n")

def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Run batch processing on all demonstration videos')
    parser.add_argument('--background', action='store_true', 
                       help='Run in background')
    args = parser.parse_args()
    
    if args.background:
        print("Starting batch processing in background...")
        print("This will process all 141 demonstration videos and may take several hours.")
        print("Progress will be logged to /local/real/jgoler/processed_demonstrations/batch_processing_log_*.txt")
        print("To monitor progress, run: tail -f /local/real/jgoler/processed_demonstrations/batch_processing_log_*.txt")
        
        # Run in background
        cmd = [sys.executable, __file__]
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid
        )
        print(f"Batch processing started in background. PID: {process.pid}")
        print(f"To check if it's still running: ps aux | grep {process.pid}")
        print(f"To stop it: kill {process.pid}")
    else:
        # Run in foreground
        run_full_batch_processing()

if __name__ == "__main__":
    main()
