import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

import pyrealsense2 as rs
import numpy as np
import cv2
import time

from copy import deepcopy

def rs_intrinsics_to_camerainfo(intr, dist_model='plumb_bob', frame_id='camera_color_optical_frame'):
    msg = CameraInfo()
    msg.width  = intr.width
    msg.height = intr.height
    msg.distortion_model = dist_model
    msg.d = [intr.coeffs[i] if i < len(intr.coeffs) else 0.0 for i in range(5)]
    msg.k = [intr.fx, 0.0, intr.ppx,
             0.0, intr.fy, intr.ppy,
             0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0]
    msg.p = [intr.fx, 0.0, intr.ppx, 0.0,
             0.0, intr.fy, intr.ppy, 0.0,
             0.0, 0.0, 1.0,      0.0]
    msg.header.frame_id = frame_id
    return msg

class RealSenseCameraNode(Node):
    """
    發布：
      /camera/color/image_raw                   (sensor_msgs/Image, bgr8)
      /camera/aligned_depth_to_color/image_raw  (sensor_msgs/Image, 16UC1, 單位 mm)
      /camera/camera_info                       (sensor_msgs/CameraInfo)
    參數：
      color_width (int, default 1280)
      color_height (int, default 720)
      color_fps (int, default 30)
      depth_width (int, default 1280)
      depth_height (int, default 720)
      depth_fps (int, default 30)
      show_image (bool, default True)  # 顯示視窗
      window_name (str, default "RealSense (color | depth)")
    """
    def __init__(self):
        super().__init__('realsense_camera')

        # ---- 參數 ----
        self.declare_parameter('color_width', 1280)
        self.declare_parameter('color_height', 720)
        self.declare_parameter('color_fps', 30)
        self.declare_parameter('depth_width', 1280)
        self.declare_parameter('depth_height', 720)
        self.declare_parameter('depth_fps', 30)
        self.declare_parameter('show_image', True)
        self.declare_parameter('window_name', 'RealSense (color | depth)')

        cw = int(self.get_parameter('color_width').value)
        ch = int(self.get_parameter('color_height').value)
        cfps = int(self.get_parameter('color_fps').value)
        dw = int(self.get_parameter('depth_width').value)
        dh = int(self.get_parameter('depth_height').value)
        dfps = int(self.get_parameter('depth_fps').value)
        self.show_image = bool(self.get_parameter('show_image').value)
        self.window_name = str(self.get_parameter('window_name').value)

        # ---- QoS ----
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.pub_color = self.create_publisher(Image, '/camera/color/image_raw', qos)
        self.pub_depth = self.create_publisher(Image, '/camera/aligned_depth_to_color/image_raw', qos)

        self.pub_color_info = self.create_publisher(CameraInfo, '/camera/color/camera_info', qos)
        self.pub_depth_info = self.create_publisher(CameraInfo, '/camera/aligned_depth_to_color/camera_info', qos)
        # self.pub_info  = self.create_publisher(CameraInfo, '/camera/camera_info', qos)

        self.bridge = CvBridge()

        # ---- RealSense pipeline ----
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
        self.config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)

        # 深度對齊到彩色
        self.align = rs.align(rs.stream.color)

        # 啟動相機
        self.profile = self.pipeline.start(self.config)
        self.get_logger().info('RealSense pipeline started.')

        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self.base_info_color = rs_intrinsics_to_camerainfo(intr, frame_id='camera_color_optical_frame')

        # 內參 -> CameraInfo 範本
        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self.base_info = rs_intrinsics_to_camerainfo(intr)
        self.base_info_depth = rs_intrinsics_to_camerainfo(intr, frame_id='camera_color_optical_frame')

        # 顯示視窗相關
        self.last_time = time.time()
        self.fps = 0.0
        if self.show_image:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        # 週期取 frame
        period = 1.0 / max(cfps, 1) * 0.8
        self.timer = self.create_timer(period, self.capture_and_publish)

    def capture_and_publish(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            aligned = self.align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                return

            color = np.asanyarray(color_frame.get_data())   # HxWx3 uint8 (BGR)
            depth = np.asanyarray(depth_frame.get_data())   # HxW uint16 (mm)

            # ---- 填時間戳與 frame_id ----
            stamp = self.get_clock().now().to_msg()

            color_msg = self.bridge.cv2_to_imgmsg(color, encoding='bgr8')
            color_msg.header.stamp = stamp
            color_msg.header.frame_id = 'camera_color_optical_frame'

            depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding='16UC1')
            depth_msg.header.stamp = stamp
            depth_msg.header.frame_id = 'camera_color_optical_frame'  # 已對齊彩色

            info_msg = self.base_info
            info_msg.header.stamp = stamp
            info_msg.header.frame_id = 'camera_color_optical_frame'

            # ---- 發布 ----
            info_color = deepcopy(self.base_info_color)
            info_color.header.stamp = stamp

            info_depth = deepcopy(self.base_info_depth)
            info_depth.header.stamp = stamp

            self.pub_color.publish(color_msg)
            self.pub_depth.publish(depth_msg)
            # self.pub_info.publish(info_msg)
            self.pub_color_info.publish(info_color)
            self.pub_depth_info.publish(info_depth)

            # ---- 視窗顯示 (可選) ----
            if self.show_image:
                # 深度轉偽彩便於觀察（自動拉伸）
                depth_valid = np.where(depth == 0, np.nan, depth)  # 0 表示無效
                # 將有效深度限制到 0.1~5.0m 之間做對比（自己可調）
                depth_m = depth_valid.astype(np.float32) / 1000.0
                dmin, dmax = 0.1, 5.0
                depth_norm = np.clip((depth_m - dmin) / (dmax - dmin), 0, 1)
                depth_norm = np.nan_to_num(depth_norm, nan=0.0)
                depth_u8 = (depth_norm * 255.0).astype(np.uint8)
                depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)

                # 統一高度後左右拼接
                if depth_color.shape[:2] != color.shape[:2]:
                    depth_color = cv2.resize(depth_color, (color.shape[1], color.shape[0]))
                stacked = np.hstack((color, depth_color))

                # FPS 計算與疊字
                now = time.time()
                dt = now - self.last_time
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps > 0 else (1.0 / dt)
                self.last_time = now
                cv2.putText(stacked, f"FPS: {self.fps:.1f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

                cv2.imshow(self.window_name, stacked)
                cv2.waitKey(1)
                # # 非阻塞鍵盤事件；按 Esc 離開
                # key = cv2.waitKey(1) & 0xFF
                # if key == 27:  # 27 = Esc
                #     self.get_logger().info("Quit by user (Esc).")
                #     rclpy.shutdown()


        except Exception as e:
            self.get_logger().warn(f'Capture/publish error: {e}')

    def destroy_node(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass
        if self.show_image:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = RealSenseCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
