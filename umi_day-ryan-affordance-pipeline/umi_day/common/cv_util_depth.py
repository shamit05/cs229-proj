import cv2
import numpy as np

def get_depth_transform_with_border(in_res, out_res):
    """ adds a border to make the input depth image square, and then resizes it to the output resolution 
    
    Args:
        in_res: (width, height) tuple for input resolution
        out_res: (width, height) tuple for output resolution
    
    Returns:
        transform function that takes depth array of shape (H, W) and returns (H, W, 1)
    """
    iw, ih = in_res
    interp_method = cv2.INTER_LINEAR  # Use linear interpolation for depth data

    # Determine the size of the square
    size = max(iw, ih)
    top = (size - ih) // 2
    bottom = size - ih - top
    left = (size - iw) // 2
    right = size - iw - left

    def transform(depth: np.ndarray):
        assert depth.shape == (ih, iw), f"Expected depth shape ({ih}, {iw}), but got {depth.shape}"
        assert depth.dtype == np.float16, f"Expected depth dtype float16, but got {depth.dtype}"
        
        # Convert to float32 for processing
        depth = depth.astype(np.float32)
        
        # Add border to make the image square (preserve NaN/inf values)
        depth = cv2.copyMakeBorder(depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=np.nan)
        
        # Resize using linear interpolation
        depth = cv2.resize(depth, out_res, interpolation=interp_method)
        
        # Convert back to float16
        depth = depth.astype(np.float16)
        
        # Add channel dimension: HxW -> HxWx1
        return depth[..., np.newaxis]
    
    return transform