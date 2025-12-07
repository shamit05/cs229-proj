import cv2
import numpy as np

def get_map_transform_with_border(in_res, out_res, dilation_size=2):
    """ adds a border to make the input image square, and then resizes it to the output resolution """
    iw, ih = in_res
    interp_method = cv2.INTER_AREA
    kernel = np.ones((dilation_size, dilation_size), np.uint8)

    # Determine the size of the square
    size = max(iw, ih)
    top = (size - ih) // 2
    bottom = size - ih - top
    left = (size - iw) // 2
    right = size - iw - left

    def transform(map: np.ndarray):
        # Handle multi-channel maps (for multi-primitive affordance)
        if map.ndim == 3:
            # Multi-channel map [H, W, C] - process each channel separately
            n_channels = map.shape[2]
            result_channels = []

            for c in range(n_channels):
                map2d = map[..., c]
                assert map2d.dtype == np.bool_, \
                    f"Expected map dtype to be bool, but got {map2d.dtype}"

                # Dilate keypoints to make them more robust to downsampling
                map2d = cv2.dilate(map2d.astype(np.uint8), kernel, iterations=1)

                # Cast to float for resizing to preserve precision
                map2d = map2d.astype(np.float32)
                # Add border to make the image square
                map2d = cv2.copyMakeBorder(map2d, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0.0)
                # Resize using INTER_AREA with float precision
                map2d = cv2.resize(map2d, out_res, interpolation=interp_method)
                # Cast back to uint8 by treating any non-zero as 1, this strategy maximizes the preserved lit pixels after downsampling
                map2d = (map2d > 0.0).astype(np.uint8)
                result_channels.append(map2d[..., None])

            # Concatenate all channels back together
            return np.concatenate(result_channels, axis=2).astype(np.uint8)
        else:
            # Single channel map [H, W] - original behavior
            map2d = map
            assert map2d.dtype == np.bool_, \
                f"Expected map dtype to be bool, but got {map2d.dtype}"

            # Dilate keypoints to make them more robust to downsampling
            map2d = cv2.dilate(map2d.astype(np.uint8), kernel, iterations=1)

            # Cast to float for resizing to preserve precision
            map2d = map2d.astype(np.float32)
            # Add border to make the image square
            map2d = cv2.copyMakeBorder(map2d, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0.0)
            # Resize using INTER_AREA with float precision
            map2d = cv2.resize(map2d, out_res, interpolation=interp_method)
            # Cast back to uint8 by treating any non-zero as 1, this strategy maximizes the preserved lit pixels after downsampling
            map2d = (map2d > 0.0).astype(np.uint8)
            return map2d[..., None].astype(np.uint8)

    return transform
