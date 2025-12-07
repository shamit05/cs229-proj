# center grasp zone finder for now ... will build on it later
# take in a video path and return a list of streaks
from streak import Streak
from masks import Mask
from typing import List
from utils import Utils
from tap_utils import TAPUtils
import pickle
import numpy as np
import os

'''
path: str # to raw time series data
    start_idx: int
    center_idx: int
    end_idx: int
    pixel_locations: Optional[Tuple[int,int]] = None
'''

class StreakFinder:
    def __init__(self, video_path: str, gripper_closed_frames_file: str, gripper_widths_pkl_path: str):
        self.video_path = video_path
        self.gripper_closed_frames_file = gripper_closed_frames_file
        self.gripper_widths_pkl_path = gripper_widths_pkl_path
        self.utils = Utils()

    def read_frame_indices(self) -> List[int]:
        assert os.path.exists(self.gripper_closed_frames_file), f"Gripper closed frames file {self.gripper_closed_frames_file} does not exist"
        with open(self.gripper_closed_frames_file, 'r') as f:
            content = f.read()
        frames = [int(frame.strip()) for frame in content.split(",") if frame.strip()]
        return sorted(frames)

    def create_streaks(self) -> List[Streak]:
        frames = self.read_frame_indices()
        assert len(frames) > 0, "No frames found in gripper closed frames file {self.gripper_closed_frames_file}"
        streaks = []
        video_length = len(self.utils.load_data(self.video_path))
        streak_start_idx = 0
        streak_end_idx = None
        streak_first_closed_frame_idx = None
        for frame_idx in range(video_length - 1):
            if frame_idx in frames and streak_first_closed_frame_idx is None:
                    streak_first_closed_frame_idx = frame_idx
            if frame_idx in frames and frame_idx + 1 not in frames:
                streak_end_idx = frame_idx
                cur_streak = Streak(path=self.video_path, start_idx=streak_start_idx, center_idx=streak_first_closed_frame_idx + ((streak_end_idx - streak_first_closed_frame_idx) // 2), end_idx=streak_end_idx, first_closed_frame_idx=streak_first_closed_frame_idx, gripper_width_path=self.gripper_widths_pkl_path)
                streaks.append(cur_streak)
                streak_start_idx = frame_idx + 1
                streak_first_closed_frame_idx = None
        return streaks

    def add_pixel_locations_to_streaks(self, streaks: List[Streak]) -> List[Streak]:
        widths = self.read_gripper_widths_pkl()
        for streak in streaks:
            center_frame_idx = streak.center_idx
            width_at_center_frame = widths[center_frame_idx]
            center_frame_mask = Mask().create_gripper_mask(width_at_center_frame, H=1440, W=1920)
            center_frame_keypoints = TAPUtils().sample_keypoints_from_vertical_edges(center_frame_mask)
            centroid = np.mean(center_frame_keypoints, axis=0).astype(int)
            streak.pixel_locations = tuple(centroid)
        return streaks
            
    



# be thoughtful about how I cut it down -> everything in here should be to standard

# we have a branch with parallel processing mostly set up, can check it out when I get there
# tap_inference_server_actor_pool_example