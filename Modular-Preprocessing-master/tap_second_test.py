from utils import Utils
import cv2

utils = Utils()
video_path = "/local/real/jgoler/right_rgb.mp4"
video_array = utils.load_video(path=video_path)

T, H, W, C = video_array.shape

lower_y = H
upper_y = int(0.7 * H)
left_x = int(0.35 * W)
right_x = int(0.65 * W)

first_image = video_array[320]
filename = "box_demonstration.jpg"

point_one = (left_x, upper_y)
point_two = (right_x, upper_y)
point_three = (right_x, lower_y)
point_four = (left_x, lower_y)

cv2.line(first_image, point_one, point_two, color=(0, 0, 255), thickness=8)
cv2.line(first_image, point_two, point_three, color=(0, 0, 255), thickness=8)
cv2.line(first_image, point_three, point_four, color=(0, 0, 255), thickness=8)
cv2.line(first_image, point_four, point_one, color=(0, 0, 255), thickness=8)

cv2.imwrite(filename, first_image)