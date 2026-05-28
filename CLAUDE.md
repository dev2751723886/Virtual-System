# 虚拟手势交互系统

基于计算机视觉的隔空手势交互系统，通过摄像头捕捉手部动作实现鼠标控制、音量调节和虚拟画板。

## 技术栈

- Python 3.12
- MediaPipe 0.10.14（手部关键点检测）
- OpenCV 4.10+（图像处理与摄像头）
- PyAutoGUI（鼠标控制）
- Pycaw（Windows 音量控制）
- NumPy（数值计算）

## 项目结构

```
main.py              主程序入口，整合三个功能模块
hand_tracker.py      HandTracker 类，MediaPipe 手部追踪封装
air_mouse.py         AirMouse 类，隔空鼠标控制
air_volume.py        AirVolume 类，隔空音量控制
virtual_canvas.py    VirtualCanvas 类，虚拟画板（支持双手）
run.bat              启动脚本
install.bat          依赖安装脚本
```

## 运行方式

```bash
# 安装依赖
pip install -r requirements.txt

# 启动
python main.py
```

启动后按键切换模式：1=鼠标 / 2=音量 / 3=画板 / q=退出

## 已知限制与注意事项

- MediaPipe 必须使用 D:\mediapipe 路径（中文用户名兼容性修复）
- 摄像头必须使用 DirectShow 后端（cv2.CAP_DSHOW），MSMF 后端不兼容
- solution_base.py 第230行路径计算已修复，升级 mediapipe 时需重新应用

## 开发规范

- 所有模块通过 main.py 统一入口调用，不单独运行子模块
- 手部关键点索引定义在 hand_tracker.py 的 Landmark 枚举中
- 新增手势功能时在对应模块的 update() 方法中实现逻辑，draw_info() 负责可视化
