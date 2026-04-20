import cv2
import pyautogui
import numpy as np
import math
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

screen_w, screen_h = pyautogui.size()
p_loc_x, p_loc_y = 0, 0
smoothness = 5

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_h, img_w, _ = img.shape
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_img)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = hand_landmarks.landmark
            for id, landmark in enumerate(landmarks):
                x = int(landmark.x * img_w)
                y = int(landmark.y * img_h)

                if id == 8:  # Index finger tip
                    target_x = np.interp(x, (0, img_w), (0, screen_w))
                    target_y = np.interp(y, (0, img_h), (0, screen_h))

                    p_loc_x = p_loc_x + (target_x - p_loc_x) / smoothness
                    p_loc_y = p_loc_y + (target_y - p_loc_y) / smoothness

                    pyautogui.moveTo(p_loc_x, p_loc_y)

    cv2.imshow("Hand Tracker", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()