from pydantic.dataclasses import dataclass
from pydantic import model_validator
from typing import Optional, Tuple, List
import os

@dataclass
class Streak:
    path: str # to raw time series data
    start_idx: int
    center_idx: int
    end_idx: int
    first_closed_frame_idx: int
    gripper_width_path: str
    pixel_locations: Optional[List[Tuple[int,int]]] = None


    def __repr__(self):
        return f"Streak(path={self.path}, start_idx={self.start_idx}, center_idx={self.center_idx}, end_idx={self.end_idx}, pixel_locations={self.pixel_locations}, first_closed_frame_idx={self.first_closed_frame_idx})"

    @model_validator(mode='before')
    @classmethod
    def validate_indices(cls, values):
        if not isinstance(values, dict):
            values = values.kwargs

        start = values.get('start_idx')
        center = values.get('center_idx')
        end = values.get('end_idx')
        for name, val in [('start_idx', start), ('center_idx', center), ('end_idx', end)]:
            if val is not None and val < 0:
                raise ValueError(f"{name} must be non-negative, got {val}")

        if start is not None and center is not None and end is not None:
            if not (start < center < end):
                raise ValueError(f"Expected start < center < end but got {start}, {center}, {end}")

        return values

    @model_validator(mode='before')
    @classmethod
    def validate_gripper_width_path(cls, values):
        if not isinstance(values, dict):
            values = values.kwargs
        
        path = values.get('gripper_width_path')

        if path is None:
            raise ValueError("gripper_width_path cannot be None")
        
        if not path.lower().endswith('.pkl'):
            raise ValueError(f"Gripper width path {path} must end with .pkl, got {path}")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Gripper width path {path} does not exist")
        
        return values
