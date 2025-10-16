#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS2 節點：訂閱 /camera/camera/color/image_raw，偵測 AprilTag 並在影像上畫出座標軸
需求：
  - OpenCV >= 4.7 (含 cv2.aruco 與 AprilTag 字典)
  - cv_bridge
  - rclpy
使用方式：
  ros2 run <your_pkg> apriltag_axis_node --ros-args -p tag_size_m:=0.04
"""

import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import configparser

default_ini_path = "/workspace/src/calib_rs/intrinsics_455.ini"

def rvec_to_rpy_deg(rvec: np.ndarray) -> tuple[float, float, float]:
    """
    將 OpenCV 的 rvec 轉成 (roll, pitch, yaw) 角度（度）。
    旋轉順序採用 ZYX（yaw→pitch→roll），符合常見航空座標系定義。
    """
    R, _ = cv2.Rodrigues(rvec.astype(np.float64))
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        pitch = np.arctan2(-R[2, 0], sy)
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:
        # 接近奇異時的 fallback
        yaw = np.arctan2(-R[0, 1], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        roll = 0.0

    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)

class AprilTagAxisNode(Node):
    def __init__(self):
        super().__init__('apriltag_axis_node')

        # --- 參數設定 ---
        # 影像主題
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        image_topic = self.get_parameter('image_topic').value

        # 相機內參 ini 檔路徑
        self.declare_parameter("intrinsics_ini", default_ini_path)
        ini_path = str(self.get_parameter("intrinsics_ini").value)
        
        # tag_size_m：AprilTag 實體邊長（公尺）
        self.declare_parameter('tag_size_m', 0.09)
        self.tag_size_m = float(self.get_parameter('tag_size_m').value)

        # 標籤家族（OpenCV 4.12 可用的 AprilTag 字典）
        self.declare_parameter('tag_family', 'APRILTAG_25h9')
        tag_family = str(self.get_parameter('tag_family').value)

        # axis_length：畫出的座標軸長度（公尺），通常可設為 tag_size_m 的一半
        self.declare_parameter('axis_length', self.tag_size_m * 0.5)
        self.axis_length = float(self.get_parameter('axis_length').value)

        # --- 內部狀態 ---
        self.bridge = CvBridge()
        self.camera_matrix: Optional[np.ndarray] = None  # (3,3)
        self.dist_coeffs: Optional[np.ndarray] = None    # (N,) 或 (1,N)
        # self.have_intrinsics = False

        # --- 預設 .ini ---
        self.FX = 909
        self.FY = 908
        self.CX = 627
        self.CY = 359

        ini_path = str(self.get_parameter("intrinsics_ini").value)
        self._load_intrinsics_from_ini(ini_path)

        self._fps_last_time = time.time()
        self._fps_frames = 0

        # --- 建立 AprilTag 偵測器 ---
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9)
        self.detector_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)

        # --- 建立訂閱者 ---
        self.image_sub = self.create_subscription(Image, image_topic, self.image_callback, 10)

        self.get_logger().warn(f'AprilTagAxisNode 啟動中：image_topic={image_topic}, tag_family={tag_family}, '
                               f'tag_size_m={self.tag_size_m:.4f}, axis_length={self.axis_length:.4f}')

    
    # 取得相機內參（一次即可）
    def _load_intrinsics_from_ini(self, ini_path: str) -> None:
        """
        從 .ini 讀相機內參。支援你的格式：
        [Intrinsic]
        0_0,0_1,0_2
        1_0,1_1,1_2
        2_0,2_1,2_2

        [Distortion]
        k1, k2, t1, t2, k3   # 其中 t1->p1, t2->p2
        """
        cfg = configparser.ConfigParser()
        read_ok = cfg.read(ini_path)
        if not read_ok:
            self.get_logger().warn(f"讀取 {ini_path} 失敗，沿用預設")
            self.camera_matrix = np.array([
                            [self.FX, 0.0,     self.CX],
                            [0.0,     self.FY, self.CY],
                            [0.0,     0.0,     1.0]], dtype=np.float64)
            self.dist_coeffs = np.zeros(5, dtype=np.float64)
            return

        # --- 先處理 Intrinsic 3x3 矩陣 ---
        if cfg.has_section("Intrinsic"):
            secI = cfg["Intrinsic"]
            def g(r, c):
                key = f"{r}_{c}"
                if key not in secI:
                    raise KeyError(f"[Intrinsic] 缺少 {key}")
                return float(secI.get(key))
            try:
                K = np.array([[g(0,0), g(0,1), g(0,2)],
                            [g(1,0), g(1,1), g(1,2)],
                            [g(2,0), g(2,1), g(2,2)]], dtype=np.float64)
                # 從 K 取 fx,fy,cx,cy
                self.FX = float(K[0,0]); self.FY = float(K[1,1])
                self.CX = float(K[0,2]); self.CY = float(K[1,2])
                self.camera_matrix = K

            except Exception as e:
                self.get_logger().warn(f"[Intrinsic] 解析失敗：{e}，沿用預設")

        # --- 再處理 Distortion ---
        if cfg.has_section("Distortion"):
            secD = cfg["Distortion"]
            def gf(name, default=0.0):
                try:
                    return float(secD.get(name))
                except Exception:
                    return default
            # t1/t2 對應 OpenCV 命名的 p1/p2
            k1 = gf("k1", 0.0)
            k2 = gf("k2", 0.0)
            p1 = gf("t1", 0.0)  # ← 映射
            p2 = gf("t2", 0.0)  # ← 映射
            k3 = gf("k3", 0.0)
            # self.have_intrinsics = True
            self.dist_coeffs = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
        else:
            # 若沒提供就保持零畸變
            self.dist_coeffs = np.zeros(5, dtype=np.float64)

        self.get_logger().info(
            f"Loaded INI: fx={self.FX:.3f}, fy={self.FY:.3f}, cx={self.CX:.3f}, cy={self.CY:.3f}, "
            f"D={self.dist_coeffs.tolist()}"
        )
    
    @staticmethod
    def _put_text_bg(img: np.ndarray, text: str, org: tuple[int, int],
                     font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.6, thickness=1) -> None:
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = org
        pad = 3
        cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + baseline + pad), (0, 0, 0), -1)
        cv2.putText(img, text, org, font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def image_callback(self, msg: Image):
        # FPS 計數（terminal 每秒印一次）
        self._fps_frames += 1
        now = time.time()
        if now - self._fps_last_time >= 1.0:
            fps = self._fps_frames / (now - self._fps_last_time)
            self.get_logger().info(f"FPS: {fps:.1f}")
            self._fps_frames = 0
            self._fps_last_time = now
            
        # 1) ROS Image -> OpenCV BGR
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge 轉換失敗：{e}')
            return

        # 2) 偵測 AprilTag
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = self.detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            # 畫出檢出的標記邊框與 ID
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            # 3) 若已有相機內參，估測姿態並畫出座標軸
            # if self.have_intrinsics and self.camera_matrix is not None and self.dist_coeffs is not None:
            if self.camera_matrix is not None and self.dist_coeffs is not None:
                # --- 用 solvePnP 逐一估姿 ---
                try:
                    for i in range(len(ids)):
                        # (1,4,2) -> (4,2)
                        img_pts = corners[i].reshape(-1, 2).astype(np.float64)

                        # 以標籤中心為原點的 3D 四角點（Z=0 平面；單位=公尺）
                        s = self.tag_size_m * 0.5
                        obj_pts = np.array([
                            [-s,  s, 0.0],  # TL
                            [ s,  s, 0.0],  # TR
                            [ s, -s, 0.0],  # BR
                            [-s, -s, 0.0],  # BL
                        ], dtype=np.float64)

                        # 針對方形平面用 IPPE_SQUARE；若無此 flag 則退回 ITERATIVE
                        flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
                        ok, rvec, tvec = cv2.solvePnP(
                            obj_pts, img_pts, self.camera_matrix, self.dist_coeffs, flags=flag
                        )
                        if not ok:
                            continue

                        rvec = rvec.reshape(3)
                        tvec = tvec.reshape(3)

                        # 畫座標軸
                        cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                        rvec, tvec, self.axis_length)

                        # 文字位置採用標籤中心點
                        cX, cY = img_pts.mean(axis=0).astype(int)

                        tag_id = int(ids[i][0])
                        roll, pitch, yaw = rvec_to_rpy_deg(rvec)

                        # 顯示：ID、XYZ(m)、RPY(deg)
                        self._put_text_bg(frame, f"id: {tag_id}",            (cX - 90, cY - 24))
                        self._put_text_bg(frame, f"X:{tvec[0]:.3f} Y:{tvec[1]:.3f} Z:{tvec[2]:.3f} m",
                                        (cX - 90, cY - 4))
                        self._put_text_bg(frame, f"R:{roll:.1f} P:{pitch:.1f} Y:{yaw:.1f} deg",
                                        (cX - 90, cY + 16))
                except Exception as e:
                    self.get_logger().warn(f'姿態估測失敗（solvePnP）：{e}')
            else:
                pass
        else:
            # 未偵測到任何標記
            pass
        # 4) 顯示影像
        cv2.imshow('AprilTag Axis', frame)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = AprilTagAxisNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()