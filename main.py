
import subprocess
import sys

try:
    import mediapipe as mp
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "mediapipe"])
    import mediapipe as mp

import cv2
import numpy as np
import winsound
import streamlit as st
st.title("Pose Recognition App")
frame_placeholder=st.empty()
stop_press=st.button("Stop")
capture_button=st.button("Capture")
enable = st.checkbox("Enable camera")

poselandmarks_list = [l.name for l in mp.solutions.pose.PoseLandmark]

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic
mp_pose = mp.solutions.pose

LEFT_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER.value
RIGHT_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
NOSE = mp_pose.PoseLandmark.NOSE.value

num = 0
for i in mp_holistic.POSE_CONNECTIONS:
    if num < 5:
        print(poselandmarks_list[i[0]], '-->', poselandmarks_list[i[1]])
    else:
        break
    num += 1

file = "your_video_file.mp4"

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    cap= st.camera_input("Posture Camera")
    #cap = cv2.VideoCapture(file)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    data = np.empty((3, len(poselandmarks_list), length))
    frame_num = 0
    while cap.isOpened():
        ret, image = cap.read()
        if not ret:
            break
        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        frame =cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame,channels="RGB")
        if results.pose_world_landmarks:
            landmarks = results.pose_world_landmarks.landmark
            for i in range(len(mp_pose.PoseLandmark)):
                data[:, i, frame_num] = (landmarks[i].x, landmarks[i].y, landmarks[i].z)
        frame_num += 1
    cap.release()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

captured_landmarks = []
reference_landmarks = None
crouch_threshold = 0.05 
bad_posture = False

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        landmark_positions = {}
        bad_posture = False
        if results.pose_landmarks:
            h, w, _ = frame.shape
            landmarks = results.pose_landmarks.landmark

            points = [
                (LEFT_SHOULDER, "LEFT_SHOULDER", (0, 255, 0)),
                (RIGHT_SHOULDER, "RIGHT_SHOULDER", (0, 255, 0)),
                (NOSE, "NOSE", (0, 255, 0)),
            ]
            for idx, name, color in points:
                lm = landmarks[idx]
                cx, cy = int(lm.x * w), int(lm.y * h)
                cy_top = max(0, cy - int(0.03 * h))
                cv2.circle(frame, (cx, cy_top), 10, color, -1)
                landmark_positions[name] = (lm.x, lm.y - 0.03, lm.z)

            l_shoulder = landmarks[LEFT_SHOULDER]
            r_shoulder = landmarks[RIGHT_SHOULDER]
            neck_x = (l_shoulder.x + r_shoulder.x) / 2
            neck_y = (l_shoulder.y + r_shoulder.y) / 2 - 0.03
            neck_z = (l_shoulder.z + r_shoulder.z) / 2
            neck_cx, neck_cy = int(neck_x * w), int(neck_y * h)
            cv2.circle(frame, (neck_cx, neck_cy), 10, (255, 0, 0), -1)
            landmark_positions["NECK"] = (neck_x, neck_y, neck_z)

            # Draw lines connecting the landmarks
            cv2.line(frame, (neck_cx, neck_cy), (int(l_shoulder.x * w), int(l_shoulder.y * h - 0.03 * h)), (255, 255, 0), 2)
            cv2.line(frame, (neck_cx, neck_cy), (int(r_shoulder.x * w), int(r_shoulder.y * h - 0.03 * h)), (255, 255, 0), 2)
            nose = landmarks[NOSE]
            nose_cx, nose_cy = int(nose.x * w), int(nose.y * h)
            cv2.line(frame, (neck_cx, neck_cy), (nose_cx, nose_cy), (255, 255, 0), 2)

            if reference_landmarks is not None:
                ref_neck_y = reference_landmarks["NECK"][1]
                cur_neck_y = landmark_positions["NECK"][1]
                if (cur_neck_y - ref_neck_y > crouch_threshold):
                    winsound.Beep(1000, 200)
                    bad_posture = True

        if bad_posture:
            cv2.putText(frame, "Bad posture! Stand up straight!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        cv2.imshow('Posture Detection', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or stop_press:
            break
        elif key == ord('c') or capture_button and landmark_positions:
            captured_landmarks.append(landmark_positions.copy())
            print("Captured landmarks:", landmark_positions)
            reference_landmarks = landmark_positions.copy()  #USE C

cap.release()
cv2.destroyAllWindows()