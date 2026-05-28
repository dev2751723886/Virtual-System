"""
虚拟手势交互系统 - 隔空鼠标 / 隔空音量 / 虚拟画板
按键说明：
  1 - 隔空鼠标模式
  2 - 隔空音量模式
  3 - 虚拟画板模式（支持双手）
  q - 退出
"""

import os
import sys
import traceback

# 修复 MediaPipe 在中文用户名路径下的兼容性问题
_mediapipe_fix = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mediapipe')
if os.path.isdir(os.path.join(_mediapipe_fix, 'python')):
    sys.path.insert(0, os.path.dirname(_mediapipe_fix))

try:
    import cv2
    import numpy as np
except Exception as e:
    print(f"[ERROR] OpenCV 导入失败: {e}")
    traceback.print_exc()
    input("按回车退出...")
    sys.exit(1)

MODE_MOUSE = 1
MODE_VOLUME = 2
MODE_CANVAS = 3
MODE_NAMES = {1: "AIR MOUSE", 2: "AIR VOLUME", 3: "VIRTUAL CANVAS"}


def draw_loading_screen(window_name, progress, status_text):
    """绘制加载页面：标题 + 进度条 + 状态文字 + 底部提示"""
    frame = np.zeros((600, 800, 3), dtype=np.uint8)

    # 标题
    cv2.putText(frame, "Virtual Gesture Control", (120, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    cv2.putText(frame, "Air Mouse / Air Volume / Virtual Canvas", (130, 225),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

    # 进度条背景
    bar_x, bar_y, bar_w, bar_h = 150, 290, 500, 22
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    # 进度条前景
    fill_w = int(bar_w * progress)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 200, 0), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)

    # 百分比
    pct_text = f"{int(progress * 100)}%"
    cv2.putText(frame, pct_text, (bar_x + bar_w + 15, bar_y + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 1)

    # 状态文字
    cv2.putText(frame, status_text, (bar_x, bar_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # 底部提示
    cv2.putText(frame, "Press Q to quit", (320, 560),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

    cv2.imshow(window_name, frame)
    cv2.waitKey(1)

# 画板模式下 1/2/3 对应的颜色
CANVAS_COLORS = {1: "Red", 2: "Yellow", 3: "Blue"}


def draw_mode_selector(frame, current_mode):
    h, w, _ = frame.shape
    modes = [
        ("[1] Mouse", MODE_MOUSE),
        ("[2] Volume", MODE_VOLUME),
        ("[3] Canvas", MODE_CANVAS),
    ]
    for i, (text, mode) in enumerate(modes):
        x = 10 + i * 170
        color = (0, 255, 0) if mode == current_mode else (200, 200, 200)
        cv2.putText(frame, text, (x, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main():
    window_name = "Virtual Gesture Control"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)

    import time

    # ---- 加载页面 ----
    draw_loading_screen(window_name, 0.0, "Initializing camera...")
    print("[INFO] 正在打开摄像头...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] 无法打开摄像头！")
        input("按回车退出...")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    draw_loading_screen(window_name, 0.2, "Testing camera connection...")
    for _ in range(3):
        ret, test_frame = cap.read()
        if ret:
            break
        time.sleep(0.1)
    else:
        print("[ERROR] 摄像头无法读取画面！")
        input("按回车退出...")
        sys.exit(1)

    draw_loading_screen(window_name, 0.4, "Loading hand tracking model...")
    time.sleep(0.3)

    # 延迟初始化：只在首次使用时创建实例
    tracker = None
    mouse = None
    volume = None
    canvas = None

    def ensure_tracker():
        nonlocal tracker
        if tracker is None:
            from hand_tracker import HandTracker
            print("[INFO] 正在加载手部检测模型...")
            tracker = HandTracker(max_hands=2)
        return tracker

    def ensure_mouse():
        nonlocal mouse
        if mouse is None:
            from air_mouse import AirMouse
            mouse = AirMouse()
        return mouse

    def ensure_volume():
        nonlocal volume
        if volume is None:
            from air_volume import AirVolume
            volume = AirVolume()
        return volume

    def ensure_canvas():
        nonlocal canvas
        if canvas is None:
            from virtual_canvas import VirtualCanvas
            canvas = VirtualCanvas()
        return canvas

    # 预加载核心模块
    draw_loading_screen(window_name, 0.6, "Preloading modules...")
    ensure_tracker()
    draw_loading_screen(window_name, 0.85, "Loading mouse control...")
    ensure_mouse()
    draw_loading_screen(window_name, 0.95, "Preparing volume control...")
    ensure_volume()

    draw_loading_screen(window_name, 1.0, "Ready!")
    time.sleep(0.5)

    current_mode = MODE_MOUSE

    print("=" * 50)
    print("  虚拟手势交互系统已启动")
    print("  按 1/2/3 切换模式，按 q 退出")
    print("=" * 50)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)

            # 统一手部检测（一次检测，三种模式共用）
            t = ensure_tracker()
            frame = t.find_hands(frame)

            if current_mode == MODE_MOUSE:
                m = ensure_mouse()
                lm_list = t.get_landmarks(frame, 0)
                if lm_list:
                    fingers = t.fingers_up(lm_list)
                    cx, cy, clicking = m.update(lm_list, fingers)
                    m.draw_info(frame, lm_list, cx, cy, clicking, fingers)

            elif current_mode == MODE_VOLUME:
                v = ensure_volume()
                lm_list = t.get_landmarks(frame, 0)
                if lm_list:
                    vol_pct, dist = v.update(lm_list)
                    v.draw_info(frame, lm_list, vol_pct, dist)

            elif current_mode == MODE_CANVAS:
                c = ensure_canvas()
                hands_data = []
                for i in range(2):
                    lm = t.get_landmarks(frame, i)
                    if lm:
                        fingers = t.fingers_up(lm)
                        label = t.get_hand_label(frame, i)
                        hands_data.append((lm, fingers, label))

                if hands_data:
                    actions, tips = c.update(hands_data)
                    c.draw_info(frame, hands_data, actions, tips)

            # 标题和模式选择
            cv2.putText(
                frame, f"Mode: {MODE_NAMES[current_mode]}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
            )
            draw_mode_selector(frame, current_mode)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("1"):
                if current_mode == MODE_CANVAS and canvas is not None:
                    canvas.color_index = 0
                    print("[画板] 颜色：红")
                else:
                    current_mode = MODE_MOUSE
                    print("[切换] 隔空鼠标模式")
            elif key == ord("2"):
                if current_mode == MODE_CANVAS and canvas is not None:
                    canvas.color_index = 1
                    print("[画板] 颜色：黄")
                else:
                    current_mode = MODE_VOLUME
                    print("[切换] 隔空音量模式")
            elif key == ord("3"):
                if current_mode == MODE_CANVAS and canvas is not None:
                    canvas.color_index = 2
                    print("[画板] 颜色：蓝")
                else:
                    current_mode = MODE_CANVAS
                    c = ensure_canvas()
                    c.hand_states.clear()
                    print("[切换] 虚拟画板模式（双手）")
            # Tab 键在画板模式下切换到其他模式
            elif key == 9:  # Tab
                if current_mode == MODE_CANVAS:
                    current_mode = MODE_MOUSE
                    print("[切换] 隔空鼠标模式")
            elif key == ord("c"):
                if current_mode == MODE_CANVAS and canvas is not None:
                    canvas.clear()
                    print("[画板] 清除画布")

    finally:
        if tracker is not None:
            tracker.release()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] 已退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[FATAL] {e}")
        traceback.print_exc()
        input("按回车退出...")
