import cv2 as cv
import mediapipe as mp
import time

class HandDetector():
    def __init__(self, mode=False, max_hands=2, detection_confidence=.6, tracking_confidence=.6):
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            model_complexity=1,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        self.draw_solution = mp.solutions.drawing_utils

        self.hand_key_points = None
        self.handedness_data = None

    def find_hands(self, frame, draw_flag=True):
        frame = cv.flip(frame, 1)
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        self.hand_key_points = results.multi_hand_landmarks
        self.handedness_data = results.multi_handedness

        if self.hand_key_points:
            for hand_landmarks in self.hand_key_points:
                if draw_flag:
                    self.draw_solution.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
        return frame

    def find_position(self, frame, hand_number=0):
        landmarks = []
        hand_label = None

        if self.hand_key_points:
            tracking_hand = self.hand_key_points[hand_number]
            hand_label = self.handedness_data[hand_number].classification[0].label  # 'Right' або 'Left'

            for id, landmark in enumerate(tracking_hand.landmark):
                height, width, _ = frame.shape
                current_x, current_y = int(landmark.x * width), int(landmark.y * height)
                landmarks.append([id, current_x, current_y])

        return landmarks, hand_label
