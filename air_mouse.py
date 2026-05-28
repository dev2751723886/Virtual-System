import pyautogui
import numpy as np
import time
from hand_tracker import Landmark

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


class AirMouse:
    """隔空鼠标控制：食指移动控制光标，食指+中指合并点击"""

    def __init__(self, smoothing=5, click_threshold=45, click_cooldown=0.35):
        self.screen_w, self.screen_h = pyautogui.size()
        self.smoothing = smoothing
        self.click_threshold = click_threshold
        self.click_cooldown = click_cooldown
        self.prev_x, self.prev_y = 0, 0
        self.clicking = False
        self.last_click_time = 0
        self.click_count = 0
        self.started = False

    def update(self, lm_list, fingers=None):
        index_tip = lm_list[Landmark.INDEX_TIP]
        middle_tip = lm_list[Landmark.MIDDLE_TIP]

        # fingers: [拇指, 食指, 中指, 无名指, 小指]，1=伸直 0=弯曲
        # 食指+中指合并 → 点击
        index_middle_close = np.sqrt(
            (index_tip[0] - middle_tip[0]) ** 2
            + (index_tip[1] - middle_tip[1]) ** 2
        ) < self.click_threshold

        clicking = index_middle_close

        now = time.time()
        if clicking and not self.clicking:
            if now - self.last_click_time > self.click_cooldown:
                pyautogui.click()
                self.last_click_time = now
                self.click_count += 1
        self.clicking = clicking

        # 只有食指伸直时才移动鼠标（点击时不移动）
        index_only = fingers is not None and fingers[1] == 1 and sum(fingers[2:]) == 0
        if not index_only or clicking:
            return int(self.prev_x), int(self.prev_y), clicking

        # 全范围映射
        raw_x = np.interp(index_tip[0], [0, 640], [0, self.screen_w])
        raw_y = np.interp(index_tip[1], [0, 480], [0, self.screen_h])
        raw_x = np.clip(raw_x, 0, self.screen_w)
        raw_y = np.clip(raw_y, 0, self.screen_h)

        if not self.started:
            self.prev_x, self.prev_y = raw_x, raw_y
            self.started = True

        # 平滑
        curr_x = self.prev_x + (raw_x - self.prev_x) / self.smoothing
        curr_y = self.prev_y + (raw_y - self.prev_y) / self.smoothing
        self.prev_x, self.prev_y = curr_x, curr_y

        pyautogui.moveTo(int(curr_x), int(curr_y))
        return int(curr_x), int(curr_y), clicking

    def draw_info(self, frame, lm_list, cursor_x, cursor_y, clicking, fingers=None):
        import cv2

        ix, iy = lm_list[Landmark.INDEX_TIP][0], lm_list[Landmark.INDEX_TIP][1]
        mx, my = lm_list[Landmark.MIDDLE_TIP][0], lm_list[Landmark.MIDDLE_TIP][1]

        index_only = fingers is not None and fingers[1] == 1 and sum(fingers[2:]) == 0

        color = (0, 0, 255) if clicking else (0, 255, 0)
        cv2.line(frame, (ix, iy), (mx, my), color, 2)

        mid_x, mid_y = (ix + mx) // 2, (iy + my) // 2
        cv2.circle(frame, (mid_x, mid_y), 12, color, -1 if clicking else 2)

        if not index_only:
            status = "Index finger only"
            color = (0, 160, 255)
        elif clicking:
            status = "CLICK!"
            color = (0, 0, 255)
        else:
            status = "Moving"
            color = (0, 255, 0)
        cv2.putText(frame, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(
            frame, f"Cursor: ({cursor_x}, {cursor_y})  Clicks: {self.click_count}",
            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )
