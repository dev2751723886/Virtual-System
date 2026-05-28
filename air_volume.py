import numpy as np
import cv2
from hand_tracker import Landmark
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


class AirVolume:
    """隔空音量控制：拇指和食指的距离映射音量"""

    def __init__(self, min_dist=30, max_dist=300):
        self.min_dist = min_dist
        self.max_dist = max_dist

        # 自适应范围：动态跟踪实际捏合距离
        self._seen_min = min_dist
        self._seen_max = max_dist

        # 初始化系统音量接口
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        self.volume = cast(interface, POINTER(IAudioEndpointVolume))
        self.vol_range = self.volume.GetVolumeRange()
        self.vol_min = self.vol_range[0]
        self.vol_max = self.vol_range[1]
        self.current_vol = 0

    def update(self, lm_list):
        """根据拇指和食指距离更新音量，返回 (vol_percent, distance)"""
        thumb_tip = lm_list[Landmark.THUMB_TIP]
        index_tip = lm_list[Landmark.INDEX_TIP]

        dist = np.sqrt(
            (thumb_tip[0] - index_tip[0]) ** 2
            + (thumb_tip[1] - index_tip[1]) ** 2
        )

        # 自适应：逐步扩展观察到的范围
        if dist > 5:  # 忽略异常小值
            self._seen_min = min(self._seen_min, dist)
            self._seen_max = max(self._seen_max, dist)

        lo = self._seen_min
        hi = max(self._seen_max, lo + 1)

        # 映射到音量
        vol = np.interp(dist, [lo, hi], [self.vol_min, self.vol_max])
        vol = np.clip(vol, self.vol_min, self.vol_max)
        self.volume.SetMasterVolumeLevel(vol, None)
        self.current_vol = int(np.interp(dist, [lo, hi], [0, 100]))
        self.current_vol = max(0, min(100, self.current_vol))

        return self.current_vol, dist

    def draw_info(self, frame, lm_list, vol_percent, dist):
        h, w, _ = frame.shape
        thumb_tip = lm_list[Landmark.THUMB_TIP]
        index_tip = lm_list[Landmark.INDEX_TIP]

        tx, ty = thumb_tip[0], thumb_tip[1]
        ix, iy = index_tip[0], index_tip[1]

        # 连线
        cv2.line(frame, (tx, ty), (ix, iy), (255, 0, 0), 3)

        # 音量条
        bar_x, bar_y = 50, 150
        bar_w, bar_h = 35, 200
        fill_h = int(bar_h * vol_percent / 100)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        cv2.rectangle(
            frame,
            (bar_x, bar_y + bar_h - fill_h),
            (bar_x + bar_w, bar_y + bar_h),
            (0, 255, 0),
            -1,
        )
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)

        cv2.putText(
            frame, f"VOL: {vol_percent}%", (bar_x - 10, bar_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
