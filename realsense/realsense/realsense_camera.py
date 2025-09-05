# realsense_camera_node.py
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

import pyrealsense2 as rs
import numpy as np
import cv2
import time

def rs_intrinsics_to_camerainfo(intr, dist_model='plumb_bob', frame_id='camera_color_optical_frame'):
    """
    將 RealSense 的內參轉為 ROS2 CameraInfo
    """
    msg = CameraInfo()
    msg.width  = intr.width
    msg.height = intr.height
    msg.distortion_model = dist_model

    # RealSense 提供的是 Brown-Conrady (k1,k2,p1,p2,k3)
    # 這裡填到 D=[k1,k2,t1,t2,k3]，對應 plumb_bob
    msg.d = [intr.coeffs[i] if i < len(intr.coeffs) else 0.0 for i in range(5)]

    # K (3x3)
    msg.k = [intr.fx, 0.0, intr.ppx,
             0.0, intr.fy, intr.ppy,
             0.0, 0.0, 1.0]

    # R (3x3) identity
    msg.r = [1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0]

    # P (3x4), 假設無立體基線 Tx
    msg.p = [intr.fx, 0.0, intr.ppx, 0.0,
             0.0, intr.fy, intr.ppy, 0.0,
             0.0, 0.0, 1.0,      0.0]

    msg.header.frame_id = frame_id
    return msg


class RealSenseCameraNode(Node):
    """
    發布：
      /camera/color/image_raw                (sensor_msgs/Image, bgr8)
      /camera/aligned_depth_to_color/image_raw (sensor_msgs/Image, 16UC1, 深度對齊到彩色)
      /camera/camera_info                    (sensor_msgs/CameraInfo, 來自彩色相機內參)
    參數：
      color_width  (int, default 640)
      color_height (int, default 480)
      color_fps    (int, default 30)
      depth_width  (int, default 640)
      depth_height (int, default 480)
      depth_fps    (int, default 30)
    """
    def __init__(self):
        super().__init__('realsense_camera')

        # ---- 參數 ----
        self.declare_parameter('color_width', 640)
        self.declare_parameter('color_height', 480)
        self.declare_parameter('color_fps', 30)
        self.declare_parameter('depth_width', 640)
        self.declare_parameter('depth_height', 480)
        self.declare_parameter('depth_fps', 30)

        cw = int(self.get_parameter('color_width').value)
        ch = int(self.get_parameter('color_height').value)
        cfps = int(self.get_parameter('color_fps').value)
        dw = int(self.get_parameter('depth_width').value)
        dh = int(self.get_parameter('depth_height').value)
        dfps = int(self.get_parameter('depth_fps').value)

        # ---- QoS ----
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.pub_color = self.create_publisher(Image, '/camera/color/image_raw', qos)
        self.pub_depth = self.create_publisher(Image, '/camera/aligned_depth_to_color/image_raw', qos)
        self.pub_info  = self.create_publisher(CameraInfo, '/camera/camera_info', qos)

        self.bridge = CvBridge()

        # ---- RealSense pipeline ----
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
        self.config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)

        # 將深度對齊到彩色座標系
        self.align = rs.align(rs.stream.color)

        # 啟動相機
        self.profile = self.pipeline.start(self.config)
        self.get_logger().info('RealSense pipeline started.')

        # 取一次內參，組 CameraInfo 範本
        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self.base_info = rs_intrinsics_to_camerainfo(intr)

        # 以計時器輪詢 frames（也可改成 Thread）
        # 這裡用 fps 的 0.8 當 timer 週期，避免阻塞
        period = 1.0 / max(cfps, 1) * 0.8
        self.timer = self.create_timer(period, self.capture_and_publish)

    def capture_and_publish(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            # 對齊深度到彩色
            aligned = self.align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                return

            # numpy 影像
            color = np.asanyarray(color_frame.get_data())   # HxWx3 uint8 BGR
            depth = np.asanyarray(depth_frame.get_data())   # HxW uint16, 單位 mm

            # ---- 填時間戳與 frame_id ----
            stamp = self.get_clock().now().to_msg()
            color_msg = self.bridge.cv2_to_imgmsg(color, encoding='bgr8')
            color_msg.header.stamp = stamp
            color_msg.header.frame_id = 'camera_color_optical_frame'

            depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding='16UC1')
            depth_msg.header.stamp = stamp
            depth_msg.header.frame_id = 'camera_color_optical_frame'  # 已對齊到 color

            info_msg = self.base_info
            info_msg.header.stamp = stamp
            # frame_id 與 color_msg 保持一致
            info_msg.header.frame_id = 'camera_color_optical_frame'

            # ---- 發布 ----
            self.pub_color.publish(color_msg)
            self.pub_depth.publish(depth_msg)
            self.pub_info.publish(info_msg)
        except Exception as e:
            self.get_logger().warn(f'Capture/publish error: {e}')

    def destroy_node(self):
        try:
            self.pipeline.stop()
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
