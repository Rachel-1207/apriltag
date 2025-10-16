#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from sensor_msgs.msg import Image
from geometry_msgs.msg import Pose, PoseArray
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose, BoundingBox2D
from cv_bridge import CvBridge
from pupil_apriltags import Detector

import configparser
from typing import Optional

import time


def rotmat_to_quat(R: np.ndarray):
    """旋轉矩陣 → 四元數 (w,x,y,z)"""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    t = m00 + m11 + m22
    if t > 0:
        S = np.sqrt(t + 1.0) * 2
        qw = 0.25 * S
        qx = (m21 - m12) / S
        qy = (m02 - m20) / S
        qz = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2
        qw = (m21 - m12) / S
        qx = 0.25 * S
        qy = (m01 + m10) / S
        qz = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2
        qw = (m02 - m20) / S
        qx = (m01 + m10) / S
        qy = 0.25 * S
        qz = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2
        qw = (m10 - m01) / S
        qx = (m02 + m20) / S
        qy = (m12 + m21) / S
        qz = 0.25 * S
    return qw, qx, qy, qz


class AprilTag3DDetectorNode(Node):
    """
    以彩色影像為主回呼。使用硬寫的相機內參 + 已知 tag 尺寸，
    利用 pupil_apriltags 的姿態估計取得 (X,Y,Z) 並在畫面疊 XYZ 軸與座標。
    """

    # # ====== 相機內參（依照 CameraInfo 寫死）======
    # FX = 612.712646484375
    # FY = 612.9278564453125
    # CX = 308.8720397949219
    # CY = 246.0611114501953
    # # 畸變假設為 0（plumb_bob，D=0）
    # K = np.array([[FX, 0.0, CX],
    #               [0.0, FY, CY],
    #               [0.0, 0.0, 1.0]], dtype=np.float64)
    # D = np.zeros(5, dtype=np.float64)
    # # ==========================================================

    def __init__(self):
        super().__init__("apriltag_3d_detector")

        # 參數（可以依需求用 --ros-args 覆蓋，但內參固定不讀 CameraInfo）
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("tag_family", "tag25h9")
        self.declare_parameter("tag_size_m", 0.090)  # 38.9 mm 黑框邊長

        self.declare_parameter("show_image", True)
        self.declare_parameter("window_name", "AprilTag 3D Annotated")
        self.declare_parameter("nthreads", 1)
        self.declare_parameter("quad_decimate", 1.0)
        self.declare_parameter("quad_sigma", 0.0)
        self.declare_parameter("refine_edges", True)
        self.declare_parameter("decode_sharpening", 0.25)
        self.declare_parameter("debug", 0)

        self.declare_parameter("save_json", False)
        self.declare_parameter("save_json_path", "apriltag_detections.json")

        self.declare_parameter("intrinsics_ini", "/home/rs/apriltag_ws/src/calib_rs/intrinsics.ini")

        self.image_topic = self.get_parameter("image_topic").value
        self.tag_family = self.get_parameter("tag_family").value
        self.tag_size_m = float(self.get_parameter("tag_size_m").value)

        self.show_image = bool(self.get_parameter("show_image").value)
        self.window_name = str(self.get_parameter("window_name").value)
        self.save_json = bool(self.get_parameter("save_json").value)
        self.save_json_path = str(self.get_parameter("save_json_path").value)

        # 先設置 default，接著由 ini 覆寫
        self.FX = 909.5665640009538
        self.FY = 908.4451301284101
        self.CX = 627.4747593899878
        self.CY = 359.46197981891095
        self.D = np.zeros(5, dtype=np.float64)

        self.K = None

        ini_path = str(self.get_parameter("intrinsics_ini").value)
        self._load_intrinsics_from_ini(ini_path)

        # 建立 K（用已載入的 FX/FY/CX/CY）
        if self.K is None:
            self.K = np.array([[self.FX, 0.0, self.CX],
                               [0.0,     self.FY, self.CY],
                               [0.0,     0.0,     1.0]], dtype=np.float64)
            
        # 檢測器
        self.detector = Detector(
            families=self.tag_family,
            nthreads=int(self.get_parameter("nthreads").value),
            quad_decimate=float(self.get_parameter("quad_decimate").value),
            quad_sigma=float(self.get_parameter("quad_sigma").value),
            refine_edges=1 if self.get_parameter("refine_edges").value else 0,
            decode_sharpening=float(self.get_parameter("decode_sharpening").value),
            debug=int(self.get_parameter("debug").value),
        )

        self.bridge = CvBridge()

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        # 訂閱與發布
        self.create_subscription(Image, self.image_topic, self.image_cb, qos)
        self.pub_img = self.create_publisher(Image, "/apriltag/annotated", 10)
        self.pub_det = self.create_publisher(Detection2DArray, "/apriltag/detections", 10)
        self.pub_pose = self.create_publisher(PoseArray, "/apriltag/poses", 10)

        if self.show_image:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        self.get_logger().info("AprilTag3DDetectorNode ready (intrinsics loaded from INI or defaults).")

        # 僅提示一次 minimize 訊息（pupil_apriltags 偶爾會噴）
        self.warned_minima = False

        self.last_ts = time.time()
        self.fps = 0.0

    # --------- 小工具：畫 XYZ 軸 ----------
    @staticmethod
    def _draw_axes(vis, K, D, R, t, axis_len=0.02, thickness=2):
        """
        在影像上畫 XYZ 軸：
        - X 紅、Y 綠、Z 藍；長度 axis_len（公尺）
        """
        obj_pts = np.float32([[0, 0, 0],
                              [axis_len, 0, 0],
                              [0, axis_len, 0],
                              [0, 0, axis_len]]).reshape(-1, 3)
        rvec, _ = cv2.Rodrigues(R.astype(np.float64))
        tvec = t.reshape(3, 1).astype(np.float64)
        img_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
        img_pts = img_pts.squeeze().astype(int)
        o, x, y, z = map(tuple, img_pts)
        cv2.line(vis, o, x, (0,   0, 255), thickness)  # X 紅
        cv2.line(vis, o, y, (0, 255,   0), thickness)  # Y 綠
        cv2.line(vis, o, z, (255, 0,   0), thickness)  # Z 藍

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
            self.get_logger().warn(f"讀取 intrinsics.ini 失敗，沿用預設：{ini_path}")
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
                self.K = K  # 直接使用檔案中的 K
            except Exception as e:
                self.get_logger().warn(f"[Intrinsic] 解析失敗：{e}，沿用預設 K")
                # 若失敗就保留原本（稍後會 fallback 建 K）
                self.K = None
        else:
            self.K = None  # 沒有就等會用 FX,FY,CX,CY 組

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
            self.D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
        else:
            # 若沒提供就保持零畸變
            self.D = np.zeros(5, dtype=np.float64)

        # 若 K 還沒成功設定，退回用 FX/FY/CX/CY 組 K
        if self.K is None:
            self.K = np.array([[self.FX, 0.0, self.CX],
                            [0.0,     self.FY, self.CY],
                            [0.0,     0.0,     1.0]], dtype=np.float64)

        self.get_logger().info(
            f"Loaded INI: fx={self.FX:.3f}, fy={self.FY:.3f}, cx={self.CX:.3f}, cy={self.CY:.3f}, "
            f"D={self.D.tolist()}"
        )


    def image_cb(self, img_msg: Image):
        # 影像轉換
        if img_msg.encoding == "mono8":
            gray = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="mono8")
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            bgr = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            vis = bgr.copy()

        det_array = Detection2DArray(); det_array.header = img_msg.header
        pose_array = PoseArray(); pose_array.header = img_msg.header

        # # 偵測 + 姿態估計（使用硬寫內參）
        # kwargs = dict(
        #     estimate_tag_pose=True,
        #     camera_params=(self.FX, self.FY, self.CX, self.CY),
        #     tag_size=self.tag_size_m
        # )

        # try:
        #     dets = self.detector.detect(gray, **kwargs)
        # except Exception as e:
        #     # pupil_apriltags 在某些情況會噴 "more than one new minima found" 的 stderr；不致命。
        #     if (not self.warned_minima) and ("minima" in str(e).lower()):
        #         self.warned_minima = True
        #         self.get_logger().warn(f"pupil_apriltags: {e}")
        #     dets = []

        # saved = []

        # for det in dets:
        #     tag_id = int(det.tag_id)
        #     margin = float(getattr(det, "decision_margin", float("nan")))
        #     center = det.center
        #     corners = det.corners
        #     cs = corners.astype(int)
        #     cx_i, cy_i = int(center[0]), int(center[1])

        #     # 畫外框 & 角點索引
        #     for i in range(4):
        #         cv2.line(vis, tuple(cs[i]), tuple(cs[(i+1) % 4]), (0, 255, 0), 2)
        #     for i, (x, y) in enumerate(cs):
        #         cv2.circle(vis, (int(x), int(y)), 3, (255, 0, 0), -1)
        #         cv2.putText(vis, str(i), (int(x)+4, int(y)-4),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA)
        #     cv2.drawMarker(vis, (cx_i, cy_i), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
        #     cv2.putText(vis, f"id={tag_id}", (cx_i+8, cy_i+18),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

        #     # 2D 訊息
        #     det2d = Detection2D(); det2d.header = img_msg.header; det2d.bbox = BoundingBox2D()
        #     c = det2d.bbox.center
        #     if hasattr(c, "position"):
        #         c.position.x = float(cx_i); c.position.y = float(cy_i)
        #         if hasattr(c, "theta"): c.theta = 0.0
        #     else:
        #         c.x = float(cx_i); c.y = float(cy_i)
        #         if hasattr(c, "theta"): c.theta = 0.0
        #     x_min, y_min = cs.min(axis=0); x_max, y_max = cs.max(axis=0)
        #     det2d.bbox.size_x = float(x_max - x_min); det2d.bbox.size_y = float(y_max - y_min)
        #     hyp = ObjectHypothesisWithPose(); hyp.hypothesis.class_id = str(tag_id); hyp.hypothesis.score = margin
        #     det2d.results.append(hyp); det_array.detections.append(det2d)

        #     # 姿態（幾何法）：pose_R / pose_t 已是相機座標系（公尺）
        #     if hasattr(det, "pose_R") and hasattr(det, "pose_t"):
        #         R = np.array(det.pose_R, dtype=np.float64)
        #         t = np.array(det.pose_t, dtype=np.float64).reshape(3, 1)

        #         # 三軸（軸長用 tag_size 的 0.5 比較顯眼）
        #         self._draw_axes(vis, self.K, self.D, R, t, axis_len=self.tag_size_m * 0.5, thickness=2)

        #         # 印出 XYZ
        #         X, Y, Z = float(t[0]), float(t[1]), float(t[2])
        #         cv2.putText(vis, f"z={Z:.3f} m", (cx_i+8, cy_i+38),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)
        #         cv2.putText(vis, f"({X:.3f},{Y:.3f},{Z:.3f}) m", (cx_i+8, cy_i+58),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 0), 2, cv2.LINE_AA)

        #         # 發 Pose
        #         pose = Pose()
        #         pose.position.x, pose.position.y, pose.position.z = X, Y, Z
        #         qw, qx, qy, qz = rotmat_to_quat(R)
        #         pose.orientation.w, pose.orientation.x = float(qw), float(qx)
        #         pose.orientation.y, pose.orientation.z = float(qy), float(qz)
        #         pose_array.poses.append(pose)

        #         saved.append({
        #             "tag_id": tag_id,
        #             "center_px": [float(center[0]), float(center[1])],
        #             "corners_px": det.corners.tolist(),
        #             "pose": {
        #                 "pose_R": R.tolist(),
        #                 "pose_t_m": [X, Y, Z],
        #                 "decision_margin": margin
        #             }
        #         })

        # FPS 計算
        now = time.time()
        dt = now - self.last_ts
        self.last_ts = now
        if dt > 0:
            self.fps = 1.0 / dt

        # 疊上 FPS
        cv2.putText(vis, f"FPS: {self.fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        # 發布影像與結果
        out_img_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        out_img_msg.header = img_msg.header
        self.pub_img.publish(out_img_msg)
        self.pub_det.publish(det_array)
        if pose_array.poses:
            self.pub_pose.publish(pose_array)

        # 視窗
        if self.show_image:
            try:
                cv2.imshow(self.window_name, vis)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f"imshow 失敗：{e}")


def main(args=None):
    rclpy.init(args=args)
    node = AprilTag3DDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.shutdown()


if __name__ == "__main__":
    main()