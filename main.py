import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
hand_landmarker = vision.HandLandmarker.create_from_options(options)
hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
drawing_utils = vision.drawing_utils

vidcap = cv2.VideoCapture(0)

winheight = 1280
winwidth = 720

frozen = False
frozen_canvas = None
rect_bounds = None
pinch_cooldown = 0.6
last_pinch_time = 0.0
pinch_threshold = 0.05

while vidcap.isOpened():
    ret, frame = vidcap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    process_frames = hand_landmarker.detect(mp_image)

    pinch_detected = False
    if process_frames.hand_landmarks:
        for lm in process_frames.hand_landmarks:
            thumb_tip = lm[4]
            index_tip = lm[8]
            dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
            if dist < pinch_threshold:
                pinch_detected = True

        if len(process_frames.hand_landmarks) == 2:
            tip1 = process_frames.hand_landmarks[0][8]
            tip2 = process_frames.hand_landmarks[1][8]

            x1, y1 = int(tip1.x * w), int(tip1.y * h)
            x2, y2 = int(tip2.x * w), int(tip2.y * h)

            if not frozen:
                rect_bounds = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    now = time.monotonic()
    if pinch_detected and (now - last_pinch_time) > pinch_cooldown:
        last_pinch_time = now
        if not frozen and rect_bounds is not None:
            frozen = True
            frozen_canvas = frame.copy()
        elif frozen:
            frozen = False
            frozen_canvas = None
            rect_bounds = None

    if frozen and frozen_canvas is not None and rect_bounds is not None:
        x_min, y_min, x_max, y_max = rect_bounds
        x_min = max(0, min(w, x_min))
        x_max = max(0, min(w, x_max))
        y_min = max(0, min(h, y_min))
        y_max = max(0, min(h, y_max))

        output = frozen_canvas.copy()
        if x_max > x_min and y_max > y_min:
            output[y_min:y_max, x_min:x_max] = frame[y_min:y_max, x_min:x_max]
            cv2.rectangle(output, (x_min, y_min), (x_max, y_max), (0, 255, 0), 4)
    else:
        output = frame.copy()
        if rect_bounds is not None:
            x_min, y_min, x_max, y_max = rect_bounds
            cv2.rectangle(output, (x_min, y_min), (x_max, y_max), (0, 255, 0), 4)

    cv2.imshow("Webcam", cv2.flip(output, 1))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

vidcap.release()
cv2.destroyAllWindows()