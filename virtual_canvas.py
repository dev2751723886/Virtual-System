import numpy as np
import cv2
import time
from hand_tracker import Landmark


class VirtualCanvas:
    """虚拟画板：双手同时作画，双手捏合画正方形"""

    COLORS = [
        (0, 0, 255),     # 红 (key 1)
        (0, 255, 255),   # 黄 (key 2)
        (255, 0, 0),     # 蓝 (key 3)
    ]
    COLOR_NAMES = ["Red", "Yellow", "Blue"]

    def __init__(self, canvas_w=640, canvas_h=480, brush_thickness=4):
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.brush_thickness = brush_thickness
        self.canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        self.color_index = 0

        # 每只手独立状态
        self.hand_states = {}
        self.last_seen = {}

        # 握拳清除冷却
        self._last_clear_time = 0

        # 双手捏合画正方形状态
        self.square_state = {
            "active": False,
            "corner_a": None,  # 左手捏合中心
            "corner_b": None,  # 右手捏合中心
        }

    @property
    def current_color(self):
        return self.COLORS[self.color_index]

    def clear(self):
        self.canvas = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
        self.hand_states.clear()
        self.last_seen.clear()
        self.square_state = {"active": False, "corner_a": None, "corner_b": None}

    def _get_state(self, label):
        if label not in self.hand_states:
            self.hand_states[label] = {"prev": None, "drawing": False}
        return self.hand_states[label]

    def _is_pinch(self, lm_list):
        """判断是否拇指+食指捏合"""
        ix, iy = lm_list[Landmark.INDEX_TIP][0], lm_list[Landmark.INDEX_TIP][1]
        tx, ty = lm_list[Landmark.THUMB_TIP][0], lm_list[Landmark.THUMB_TIP][1]
        dist = np.sqrt((ix - tx) ** 2 + (iy - ty) ** 2)
        return dist < 40, ((ix + tx) // 2, (iy + ty) // 2)

    def _is_fist(self, lm_list):
        """判断是否握拳：所有指尖靠近手掌中心"""
        # 手掌中心 = 四指 MCP 的平均值
        palm_x = np.mean([lm_list[i][0] for i in [
            Landmark.INDEX_MCP, Landmark.MIDDLE_MCP, Landmark.RING_MCP, Landmark.PINKY_MCP
        ]])
        palm_y = np.mean([lm_list[i][1] for i in [
            Landmark.INDEX_MCP, Landmark.MIDDLE_MCP, Landmark.RING_MCP, Landmark.PINKY_MCP
        ]])

        # 手掌大小参考 = 手腕到中指 MCP 的距离
        wx, wy = lm_list[Landmark.WRIST][0], lm_list[Landmark.WRIST][1]
        mx, my = lm_list[Landmark.MIDDLE_MCP][0], lm_list[Landmark.MIDDLE_MCP][1]
        palm_size = np.sqrt((mx - wx) ** 2 + (my - wy) ** 2)
        if palm_size < 1:
            return False

        # 所有指尖到手掌中心的距离，都小于手掌大小的 0.5 倍则为握拳
        tips = [Landmark.THUMB_TIP, Landmark.INDEX_TIP, Landmark.MIDDLE_TIP,
                Landmark.RING_TIP, Landmark.PINKY_TIP]
        for tip in tips:
            dx = lm_list[tip][0] - palm_x
            dy = lm_list[tip][1] - palm_y
            if np.sqrt(dx ** 2 + dy ** 2) > palm_size * 0.5:
                return False
        return True

    def update(self, hands_data):
        """
        hands_data: list of (lm_list, fingers, hand_label)
        """
        actions = []
        tips = []
        now = time.time()
        seen_labels = set()

        # 收集每只手的捏合状态
        pinch_info = {}  # label -> (is_pinch, center)

        for lm_list, fingers, hand_label in hands_data:
            seen_labels.add(hand_label)
            self.last_seen[hand_label] = now

            ix, iy = lm_list[Landmark.INDEX_TIP][0], lm_list[Landmark.INDEX_TIP][1]
            state = self._get_state(hand_label)

            is_pinch, pinch_center = self._is_pinch(lm_list)
            pinch_info[hand_label] = (is_pinch, pinch_center)

        # 判断是否两只手都捏合
        both_pinch = (
            len(pinch_info) == 2
            and all(p[0] for p in pinch_info.values())
        )

        # 判断是否两只手都握拳（带 1 秒冷却）
        both_fist = (
            len(hands_data) == 2
            and all(self._is_fist(f[0]) for f in hands_data)
            and now - self._last_clear_time > 1.0
        )

        if both_fist:
            # 双手握拳 → 清除
            self.clear()
            self._last_clear_time = now
            actions = ["CLEAR", "CLEAR"]
            tips = [(lm[Landmark.INDEX_TIP][0], lm[Landmark.INDEX_TIP][1]) for lm, _, _ in hands_data]
        elif both_pinch:
            # 两只手都捏合 → 画正方形
            centers = [p[1] for p in pinch_info.values()]
            self.square_state["active"] = True
            self.square_state["corner_a"] = centers[0]
            self.square_state["corner_b"] = centers[1]
            actions = ["SQUARE", "SQUARE"]
            tips = centers

            # 暂停所有画笔状态
            for label in pinch_info:
                st = self._get_state(label)
                st["drawing"] = False
                st["prev"] = None
        else:
            # 如果之前正在画正方形，现在松手了，提交到画布
            if self.square_state["active"]:
                self._commit_square()
                self.square_state["active"] = False

            # 正常单手画笔逻辑
            for lm_list, fingers, hand_label in hands_data:
                ix, iy = lm_list[Landmark.INDEX_TIP][0], lm_list[Landmark.INDEX_TIP][1]
                state = self._get_state(hand_label)
                action = None

                is_pinch, _ = pinch_info[hand_label]

                # 食指伸出（非捏合）→ 画笔
                if not is_pinch and fingers[1] == 1 and sum(fingers) <= 2:
                    if state["drawing"] and state["prev"] is not None:
                        px, py = state["prev"]
                        gap = np.sqrt((ix - px) ** 2 + (iy - py) ** 2)
                        if gap < 150:
                            thickness = max(2, int(self.brush_thickness - gap / 30))
                            cv2.line(
                                self.canvas, (px, py), (ix, iy),
                                self.current_color, thickness,
                            )
                    state["prev"] = (ix, iy)
                    state["drawing"] = True
                    action = "DRAW"

                else:
                    state["drawing"] = False
                    state["prev"] = None

                actions.append(action)
                tips.append((ix, iy))

        # 超过1秒没看到的手，清除状态
        for label in list(self.hand_states.keys()):
            if label not in seen_labels:
                if now - self.last_seen.get(label, 0) > 1.0:
                    self.hand_states[label]["drawing"] = False
                    self.hand_states[label]["prev"] = None

        return actions, tips

    def _commit_square(self):
        """将双手捏合的矩形绘制到画布上"""
        a = self.square_state["corner_a"]
        b = self.square_state["corner_b"]
        if a is None or b is None:
            return
        # 两点作为对角线，画正方形：取两点构成的最大正方形
        x1, y1 = a
        x2, y2 = b
        # 以两点中心为正方形中心，边长取两点距离
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        side = int(max(abs(x2 - x1), abs(y2 - y1)))
        if side < 5:
            return
        half = side // 2
        pt1 = (cx - half, cy - half)
        pt2 = (cx + half, cy + half)
        cv2.rectangle(self.canvas, pt1, pt2, self.current_color, self.brush_thickness)

    def draw_info(self, frame, hands_data, actions, tips):
        for i, (action, tip) in enumerate(zip(actions, tips)):
            ix, iy = tip
            if action == "DRAW":
                cv2.circle(frame, (ix, iy), 6, self.current_color, -1)
            elif action == "CLEAR":
                cv2.putText(
                    frame, "CLEARED", (200, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3,
                )

        # 实时预览正方形（双手捏合中）
        if self.square_state["active"] and self.square_state["corner_a"] and self.square_state["corner_b"]:
            a = self.square_state["corner_a"]
            b = self.square_state["corner_b"]
            cx, cy = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            side = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])))
            if side >= 5:
                half = side // 2
                pt1 = (cx - half, cy - half)
                pt2 = (cx + half, cy + half)
                cv2.rectangle(frame, pt1, pt2, self.current_color, 2)
            # 画两手连线
            cv2.line(frame, a, b, (0, 255, 0), 1)

        drawing_hands = sum(
            1 for st in self.hand_states.values() if st["drawing"]
        )
        cv2.putText(
            frame, f"Hands: {len(hands_data)}  Drawing: {drawing_hands}",
            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
        cv2.putText(
            frame, f"Color: {self.COLOR_NAMES[self.color_index]}", (10, 88),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.current_color, 2,
        )
        cv2.putText(
            frame, "2-hand Pinch=Square | 1-idx Draw | 2-fist Clear",
            (10, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
        )

        # 混合画布
        mask = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        cv2.add(bg, fg, dst=frame)
