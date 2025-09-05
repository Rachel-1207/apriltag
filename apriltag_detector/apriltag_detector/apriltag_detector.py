import json
from pathlib import Path
import numpy as np
import cv2

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose, PoseArray
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from std_msgs.msg import Header
from cv_bridge import CvBridge
from pupil_apriltags import Detector

from message_filters import Subscriber, ApproximateTimeSynchronizer


class AprilTagDetectorNode(Node):
    """
    /image_rect (sensor_msgs/Image)
    [/camera_info] (sensor_msgs/CameraInfo)  -- 可選，有的話自動啟用姿態估計

    發佈：
    /apriltag/annotated (sensor_msgs/Image)          -- 標註影像
    /apriltag/detections (vision_msgs/Detection2DArray) -- 2D 偵測結果（必定有）
    /apriltag/poses (geometry_msgs/PoseArray)        -- 若啟用姿態估計才有
    """

    def __init__(self):
        super().__init__("apriltag_detector")

        # 讓偵測器去接 RealSense 節點發的影像與內參
        self.declare_parameter("image_topic", "/camera/color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        
        self.declare_parameter("tag_family", "tag36h11")
        self.declare_parameter("nthreads", 1)
        self.declare_parameter("quad_decimate", 1.0)
        self.declare_parameter("quad_sigma", 0.0)
        self.declare_parameter("refine_edges", True)
        self.declare_parameter("decode_sharpening", 0.25)
        self.declare_parameter("debug", 0)
        # 若提供 tag_size_m (>0) 且 camera_info 有效 → 啟用姿態估計
        self.declare_parameter("tag_size_m", 0.0)
        # 可選：在本機另存 JSON 檔
        self.declare_parameter("save_json", False)
        self.declare_parameter("save_json_path", "apriltag_detections.json")

        img_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        cam_topic = self.get_parameter("camera_info_topic").get_parameter_value().string_value

        # 檢測器
        self.detector = Detector(
            families=self.get_parameter("tag_family").get_parameter_value().string_value,
            nthreads=int(self.get_parameter("nthreads").get_parameter_value().integer_value),
            quad_decimate=float(self.get_parameter("quad_decimate").get_parameter_value().double_value),
            quad_sigma=float(self.get_parameter("quad_sigma").get_parameter_value().double_value),
            refine_edges=1 if self.get_parameter("refine_edges").get_parameter_value().bool_value else 0,
            decode_sharpening=float(self.get_parameter("decode_sharpening").get_parameter_value().double_value),
            debug=int(self.get_parameter("debug").get_parameter_value().integer_value),
        )

        self.tag_size_m = float(self.get_parameter("tag_size_m").get_parameter_value().double_value)
        self.save_json = self.get_parameter("save_json").get_parameter_value().bool_value
        self.save_json_path = self.get_parameter("save_json_path").get_parameter_value().string_value

        self.bridge = CvBridge()

        # Publisher
        self.pub_img = self.create_publisher(Image, "/apriltag/annotated", 10)
        self.pub_det = self.create_publisher(Detection2DArray, "/apriltag/detections", 10)
        self.pub_pose = self.create_publisher(PoseArray, "/apriltag/poses", 10)

        # 同步訂閱 Image + CameraInfo（CameraInfo 可缺）
        self.img_sub = Subscriber(self, Image, img_topic)
        self.cam_sub = Subscriber(self, CameraInfo, cam_topic)
        self.sync = ApproximateTimeSynchronizer([self.img_sub, self.cam_sub], queue_size=10, slop=0.1)
        self.sync.registerCallback(self.callback)

        self.get_logger().info("AprilTagDetectorNode ready.")

    # 畫十字
    @staticmethod
    def _draw_cross(img, pt, size=6, color=(0, 255, 255), thickness=2):
        x, y = int(pt[0]), int(pt[1])
        cv2.line(img, (x - size, y), (x + size, y), color, thickness)
        cv2.line(img, (x, y - size), (x, y + size), color, thickness)

    @staticmethod
    def _camera_params_from_info(info: CameraInfo):
        # 假設沒有畸變或畸變很小；pupil_apriltags 只需要 (fx, fy, cx, cy)
        fx = info.k[0]
        fy = info.k[4]
        cx = info.k[2]
        cy = info.k[5]
        return (fx, fy, cx, cy)

    def callback(self, img_msg: Image, cam_msg: CameraInfo):
        # 轉 OpenCV 灰階
        cv_img = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="mono8")
        vis = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)

        # 決定是否做姿態估計
        estimate_pose = self.tag_size_m > 0.0 and cam_msg is not None
        kwargs = {}
        if estimate_pose:
            kwargs = dict(
                estimate_tag_pose=True,
                camera_params=self._camera_params_from_info(cam_msg),
                tag_size=self.tag_size_m,
            )

        # 偵測
        dets = self.detector.detect(cv_img, **kwargs)

        # 2D 結果訊息
        det_array = Detection2DArray()
        det_array.header = img_msg.header

        # 3D 姿態（若啟用）
        pose_array = PoseArray()
        pose_array.header = img_msg.header

        # 另存 JSON（可選）
        saved = []
        for det in dets:
            tag_id = int(det.tag_id)
            family = getattr(det, "tag_family", "unknown")
            hamming = int(getattr(det, "hamming", -1))
            margin = float(getattr(det, "decision_margin", float("nan")))
            center = det.center
            corners = det.corners

            # 畫四邊形、角點索引、中心十字
            cs = corners.astype(int)
            for i in range(4):
                cv2.line(vis, tuple(cs[i]), tuple(cs[(i + 1) % 4]), (0, 255, 0), 2)
            for i, (x, y) in enumerate(cs):
                cv2.circle(vis, (int(x), int(y)), 3, (255, 0, 0), -1)
                cv2.putText(vis, str(i), (int(x) + 4, int(y) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
            self._draw_cross(vis, center)

            cx, cy = int(center[0]), int(center[1])
            cv2.putText(vis, f"id={tag_id}", (cx + 8, cy - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(vis, f"family={family}", (cx + 8, cy + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(vis, f"hamming={hamming}  margin={margin:.2f}", (cx + 8, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(vis, f"center=({cx},{cy})", (cx + 8, cy + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            # ---- 填 2D 訊息（vision_msgs/Detection2D） ----
            det2d = Detection2D()
            det2d.header = img_msg.header
            det2d.bbox.center.x = float(cx)
            det2d.bbox.center.y = float(cy)
            # 外接框（簡單 min/max）
            x_min, y_min = cs.min(axis=0)
            x_max, y_max = cs.max(axis=0)
            det2d.bbox.size_x = float(x_max - x_min)
            det2d.bbox.size_y = float(y_max - y_min)

            # 用 ObjectHypothesisWithPose 填入 tag_id 與 score（用 decision_margin 近似）
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(tag_id)          # class_id 以文字形式放 tag_id
            hyp.hypothesis.score = float(margin)           # 非真正機率，僅作相對品質指標
            det2d.results.append(hyp)
            det_array.detections.append(det2d)

            # ---- 若有姿態估計，填 PoseArray，並在影像上標示 Z 與軸 ----
            pose_dict = None
            if estimate_pose and hasattr(det, "pose_R") and hasattr(det, "pose_t"):
                R = np.array(det.pose_R, dtype=np.float64)
                t = np.array(det.pose_t, dtype=np.float64).reshape(3, 1)
                pose = Pose()
                # camera frame：x 右、y 下、z 前（依相機與套件定義，注意與 ROS 標準的差異）
                pose.position.x = float(t[0])
                pose.position.y = float(t[1])
                pose.position.z = float(t[2])
                # 將 R 轉 quaternion
                rvec, _ = cv2.Rodrigues(R)
                # 用 OpenCV 的 rvec->quat，需要自己轉；這裡走 rvec->rotmat->quat 的安全作法
                # （OpenCV 不直接給 quat；用 scipy 會多相依，此處手寫）
                # rot to quaternion:
                qw = np.sqrt(1.0 + R[0, 0] + R[1, 1] + R[2, 2]) / 2.0
                qx = (R[2, 1] - R[1, 2]) / (4.0 * qw)
                qy = (R[0, 2] - R[2, 0]) / (4.0 * qw)
                qz = (R[1, 0] - R[0, 1]) / (4.0 * qw)
                pose.orientation.w = float(qw)
                pose.orientation.x = float(qx)
                pose.orientation.y = float(qy)
                pose.orientation.z = float(qz)
                pose_array.poses.append(pose)

                # 在影像上簡單標 z 距離
                cv2.putText(vis, f"z={float(t[2]):.3f}m", (cx + 8, cy + 56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

                pose_dict = {
                    "pose_R": R.tolist(),
                    "pose_t_m": [float(t[0]), float(t[1]), float(t[2])],
                    "pose_err": float(getattr(det, "pose_err", np.nan)),
                }

            # 保存到 JSON 的字典
            saved.append({
                "tag_id": tag_id,
                "tag_family": family,
                "hamming": hamming,
                "decision_margin": margin,
                "center_px": [float(center[0]), float(center[1])],
                "corners_px": det.corners.tolist(),
                **({"pose": pose_dict} if pose_dict else {})
            })

        # 發佈影像
        out_img_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        out_img_msg.header = img_msg.header
        self.pub_img.publish(out_img_msg)

        # 發佈 2D 偵測
        self.pub_det.publish(det_array)

        # 發佈 3D 姿態（只有在 estimate_pose==True 時才有內容）
        if len(pose_array.poses) > 0:
            self.pub_pose.publish(pose_array)

        # 可選：另存 JSON
        if self.save_json:
            rec = {
                "header": {
                    "stamp": {"sec": img_msg.header.stamp.sec, "nanosec": img_msg.header.stamp.nanosec},
                    "frame_id": img_msg.header.frame_id
                },
                "camera": {
                    "fx": cam_msg.k[0], "fy": cam_msg.k[4], "cx": cam_msg.k[2], "cy": cam_msg.k[5]
                } if estimate_pose else None,
                "tag_size_m": self.tag_size_m if estimate_pose else None,
                "detections": saved
            }
            try:
                Path(self.save_json_path).parent.mkdir(parents=True, exist_ok=True)
                with open(self.save_json_path, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=2)
            except Exception as e:
                self.get_logger().warn(f"寫入 JSON 失敗：{e}")


def main(args=None):
    rclpy.init(args=args)
    node = AprilTagDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
