import cv2
imoprt mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

video_path = 'video.mov'

vidcap = cv2.VideoCapture(video_path)

winheight = 1280
winwidth = 720

while vidcap.isOpened():
    ret, frame = vidcap.read()
    if not ret:
        break
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(min_detection_confidence = 0.5, min_tracking_confidence = 0.5) as hands:
        process_frames = hands.process(rgb_frame)
    
    if process_frames.multi_hand_landmarks:
        for lm in process_frames.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)