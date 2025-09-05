# file_node.py  —  一次性：讀檔 → 偵測 → 輸出 out.png（不估姿態）
import cv2
import json
import csv
import numpy as np
from pathlib import Path

import rclpy
from rclpy.node import Node
from pupil_apriltags import Detector

from ament_index_python.packages import get_package_share_directory

class AprilTagFileNode(Node):
    def __init__(self):
        super().__init__("apriltag_file")

        # 參數：圖片路徑、輸出檔名（預設讀套件內 data/test_image.png）
        self.declare_parameter("image_path", "")
        self.declare_parameter("out_image", "out.png")
        self.declare_parameter("out_json", "out.json")
        self.declare_parameter("out_csv", "out.csv")

        img_param = self.get_parameter("image_path").get_parameter_value().string_value
        if img_param:
            image_path = Path(img_param)
        else:
            # 1) 優先找你執行指令的當前資料夾
            cwd_candidate = Path.cwd() / "test_image.png"
            if cwd_candidate.exists():
                image_path = cwd_candidate
            else:
                # 2) 用 ament 找套件 share 目錄：share/apriltag_detector/data/test_image.png
                share_dir = Path(get_package_share_directory("apriltag_detector"))
                image_path = share_dir / "data" / "test_image.png"


        out_img = self.get_parameter("out_image").get_parameter_value().string_value
        out_json = self.get_parameter("out_json").get_parameter_value().string_value
        out_csv  = self.get_parameter("out_csv").get_parameter_value().string_value

        self.get_logger().info(f"讀取影像：{image_path}")
        img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            raise FileNotFoundError(f"讀不到影像：{image_path}")

        vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

        # 建立偵測器（與你原本相同參數）
        detector = Detector(
            families="tag36h11",
            nthreads=1,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0,
        )

        results = detector.detect(img_gray)
        self.get_logger().info(f"偵測到 {len(results)} 個標籤")

        export = {"image_path": str(image_path), "detections": []}

        def draw_cross(img, pt, size=6, color=(0, 255, 255), thickness=2):
            x, y = int(pt[0]), int(pt[1])
            cv2.line(img, (x - size, y), (x + size, y), color, thickness)
            cv2.line(img, (x, y - size), (x, y + size), color, thickness)

        for det in results:
            tag_id = int(det.tag_id)
            family = getattr(det, "tag_family", "unknown")
            hamming = int(getattr(det, "hamming", -1))
            margin = float(getattr(det, "decision_margin", float("nan")))
            center = det.center
            corners = det.corners

            cs = corners.astype(int)
            for i in range(4):
                cv2.line(vis, tuple(cs[i]), tuple(cs[(i + 1) % 4]), (0, 255, 0), 2)
            for i, (x, y) in enumerate(cs):
                cv2.circle(vis, (int(x), int(y)), 3, (255, 0, 0), -1)
                cv2.putText(vis, str(i), (int(x) + 4, int(y) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
            draw_cross(vis, center)

            cx, cy = int(center[0]), int(center[1])
            cv2.putText(vis, f"id={tag_id}", (cx + 8, cy - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(vis, f"family={family}", (cx + 8, cy + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(vis, f"hamming={hamming} margin={margin:.2f}", (cx + 8, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(vis, f"center=({cx},{cy})", (cx + 8, cy + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            # 外接框/面積（像素）
            x_min, y_min = cs.min(axis=0)
            x_max, y_max = cs.max(axis=0)
            bbox_w, bbox_h = int(x_max - x_min), int(y_max - y_min)
            area = float(cv2.contourArea(cs.reshape(-1, 1, 2)))
            cv2.rectangle(vis, (x_min, y_min), (x_max, y_max), (0, 165, 255), 1)
            cv2.putText(vis, f"bbox={bbox_w}x{bbox_h} area={int(area)}", (cx + 8, cy + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

            export["detections"].append({
                "tag_id": tag_id,
                "tag_family": family,
                "hamming": hamming,
                "decision_margin": margin,
                "center_px": [float(center[0]), float(center[1])],
                "corners_px": corners.tolist(),
                "bbox_px": [int(x_min), int(y_min), bbox_w, bbox_h],
                "area_px2": area,
                # 預留姿態欄位
                "pose_R": None, "pose_t_m": None, "pose_err": None, "euler_deg_xyz": None
            })

        # 輸出
        cv2.imwrite(out_img, vis)
        self.get_logger().info(f"已輸出結果圖：{out_img}")

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(export, f, ensure_ascii=False, indent=2)
        self.get_logger().info(f"已輸出 JSON：{out_json}")

        # CSV
        csv_header = [
            "tag_id","tag_family","hamming","decision_margin",
            "center_x","center_y","c0x","c0y","c1x","c1y","c2x","c2y","c3x","c3y",
            "bbox_x","bbox_y","bbox_w","bbox_h","area_px2","pose_R","pose_t_m","pose_err","euler_deg_xyz"
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(csv_header)
            for d in export["detections"]:
                c = np.array(d["corners_px"]).reshape(4, 2)
                w.writerow([
                    d["tag_id"], d["tag_family"], d["hamming"], f"{d['decision_margin']:.4f}",
                    f"{d['center_px'][0]:.2f}", f"{d['center_px'][1]:.2f}",
                    int(c[0,0]), int(c[0,1]), int(c[1,0]), int(c[1,1]),
                    int(c[2,0]), int(c[2,1]), int(c[3,0]), int(c[3,1]),
                    d["bbox_px"][0], d["bbox_px"][1], d["bbox_px"][2], d["bbox_px"][3],
                    int(d["area_px2"]), d["pose_R"], d["pose_t_m"], d["pose_err"], d["euler_deg_xyz"]
                ])
        self.get_logger().info(f"已輸出 CSV：{out_csv}")

def main(args=None):
    rclpy.init(args=args)
    node = AprilTagFileNode()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
