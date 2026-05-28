import mediapipe as mp
import cv2
import numpy as np
from enum import IntEnum


class Landmark(IntEnum):
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    INDEX_MCP = 5
    MIDDLE_MCP = 9
    RING_MCP = 13
    PINKY_MCP = 17
    THUMB_IP = 3
    INDEX_PIP = 6
    MIDDLE_PIP = 10
    RING_PIP = 14
    PINKY_PIP = 18


class HandTracker:
    def __init__(self, max_hands=1, detection_confidence=0.6, tracking_confidence=0.6):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.results = None

    def find_hands(self, frame, draw=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)
        if self.results.multi_hand_landmarks and draw:
            for hand_lm in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_lm, self.mp_hands.HAND_CONNECTIONS
                )
        return frame

    def get_landmarks(self, frame, hand_index=0):
        """返回21个关键点的像素坐标列表，无手则返回None"""
        if not self.results or not self.results.multi_hand_landmarks:
            return None
        if hand_index >= len(self.results.multi_hand_landmarks):
            return None
        h, w, _ = frame.shape
        lm_list = []
        for lm in self.results.multi_hand_landmarks[hand_index].landmark:
            lm_list.append((int(lm.x * w), int(lm.y * h), lm.z))
        return lm_list

    def distance(self, lm_list, p1, p2):
        """计算两个关键点之间的像素距离"""
        x1, y1 = lm_list[p1][0], lm_list[p1][1]
        x2, y2 = lm_list[p2][0], lm_list[p2][1]
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def fingers_up(self, lm_list):
        """判断哪些手指是伸直的，返回 [拇指, 食指, 中指, 无名指, 小指]"""
        fingers = []

        # 拇指：tip.x > ip.x (右手) 或 tip.x < ip.x (左手)
        # 简化：用tip和ip的距离判断
        if lm_list[Landmark.THUMB_TIP][0] > lm_list[Landmark.THUMB_IP][0]:
            fingers.append(1)
        else:
            fingers.append(0)

        # 其余四指：tip.y < pip.y 表示伸直
        for tip, pip in [
            (Landmark.INDEX_TIP, Landmark.INDEX_PIP),
            (Landmark.MIDDLE_TIP, Landmark.MIDDLE_PIP),
            (Landmark.RING_TIP, Landmark.RING_PIP),
            (Landmark.PINKY_TIP, Landmark.PINKY_PIP),
        ]:
            if lm_list[tip][1] < lm_list[pip][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def get_hand_label(self, frame, hand_index=0):
        """返回 'Left' 或 'Right'，无手则返回 'Unknown'"""
        if not self.results or not self.results.multi_handedness:
            return "Unknown"
        if hand_index >= len(self.results.multi_handedness):
            return "Unknown"
        return self.results.multi_handedness[hand_index].classification[0].label

    def release(self):
        self.hands.close()
