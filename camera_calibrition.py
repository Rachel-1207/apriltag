#!/usr/bin/env python3
# -*- coding: utf-8 -*-

''' pip install opencv-contrib-python pyrealsense2 '''

import os
import sys
import glob
import time
import pickle
import configparser

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except Exception:
    print("No pyrealsense2。Piease install: pip install pyrealsense2")
    sys.exit(1)

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

# ====================== 固定參數（內建預設） ======================

# RealSense 影像設定
WIDTH = 640
HEIGHT = 360
FPS = 30
# WIDTH = 1280
# HEIGHT = 720
# FPS = 30


# 需要拍幾張影像
NUM_IMAGES = 30

# --- 校正門檻 ---
MIN_SHOTS_TO_CALIB   = 12   # 至少拍到這麼多才允許進入校正
MIN_VALID_IMAGES     = 8    # 校正過程中至少需要這麼多有效影像

# --- 影像品質/覆蓋度門檻（自動過濾不良張） ---
VAR_MIN_LAPLACIAN    = 80.0   # 模糊判斷門檻（越小越容易被判定為模糊；依你的實況調整）
SPREAD_MIN_FRACTION  = 0.18   # 角點分布「佔畫面比」門檻（越低代表板子太小或都擠在角落）

# Charuco 版設定（請填實際尺寸，單位：公尺）
CHARUCO_COLS = 10           # squaresX（橫向方格數）
CHARUCO_ROWS = 14           # squaresY（縱向方格數）
SQUARE_LEN_M = 0.0200       # 每個白色方格邊長（例如 30 mm → 0.030）
MARKER_LEN_M = 0.0150       # ArUco marker 黑色格子的邊長（22 mm → 0.022）

# 納入校正的每張影像最少 Charuco 角點數
MIN_CORNERS_PER_IMAGE = 10

# # 輸出資料夾與檔名
# OUT_ROOT = "./calib_rs"
# PIC_DIR = os.path.join(OUT_ROOT, "pic")
OUT_ROOT = str(BASE_DIR / "calib_rs")
PIC_DIR = os.path.join(OUT_ROOT, "pic")
INI_FILENAME = "intrinsics_455.ini"      # 存在 OUT_ROOT

# ArUco 檢視/輸出設定
ARUCO_CHECK_DIR = os.path.join(OUT_ROOT, "aruco_check")  # 標註圖輸出資料夾
MAX_DISPLAY_W = 1280                                     # 預覽視窗的最大寬度
ARUCO_DICT_NAME = cv2.aruco.DICT_4X4_100                # 與校正一致

# ========================================================================



def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path

def get_aruco_predefined():
    """取得 ArUco 字典（相容不同 OpenCV 版本的 API）"""
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(ARUCO_DICT_NAME)
    return cv2.aruco.Dictionary_get(ARUCO_DICT_NAME)

def _resize_for_display(img, max_w=1280):
    h, w = img.shape[:2]
    if w <= max_w: 
        return img
    scale = max_w / float(w)
    return cv2.resize(img, (int(w*scale), int(h*scale)))

def review_and_save_aruco(pic_dir: str, out_dir: str):
    """
    逐張顯示 ArUco 偵測結果；Enter/Space：存這張並看下一張；Esc/q：結束檢視。
    存到 out_dir，檔名加 _aruco.jpg。
    """
    images = sorted(glob.glob(os.path.join(pic_dir, "camera-pic-of-charucoboard-*.jpg")))
    if not images:
        print(f"[Check] No images to view:{pic_dir}")
        return

    ensure_dir(out_dir)
    aruco_dict = get_aruco_predefined()
    # 兼容 OpenCV 4.x 舊新參數
    params = cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco, "DetectorParameters_create") else None

    print(f"[Check] Start viewing ArUco one by one ({len(images)} in total)")
    print("Operation: Enter/Space=save and view the next picture, Esc/q=end")

    cv2.namedWindow("Aruco Check", cv2.WINDOW_NORMAL)
    idx = 0
    while idx < len(images):
        path = images[idx]
        img = cv2.imread(path)
        if img is None:
            print(f"[Check] Read failed:{path}")
            idx += 1
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if params is None:
            corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict)
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

        vis = img.copy()
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            info = f"{os.path.basename(path)} | detected={len(ids)}"
        else:
            info = f"{os.path.basename(path)} | detected=0"

        # 疊提示文字
        h, w = vis.shape[:2]
        cv2.putText(vis,
                    "Enter/Space: save & next | Esc/q: quit",
                    (20, h - 20),  # 座標改在左下角往上 20px
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA)

        # cv2.putText(vis, "Enter/Space: save & next | Esc/q: quit",
        #             (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)

        disp = _resize_for_display(vis, MAX_DISPLAY_W)
        cv2.imshow("Aruco Check", disp)
        cv2.setWindowTitle("Aruco Check", info)

        key = cv2.waitKey(0) & 0xFF
        if key in (13, 32):  # Enter 或 Space
            stem, _ = os.path.splitext(os.path.basename(path))
            out_path = os.path.join(out_dir, f"{stem}_aruco.jpg")
            cv2.imwrite(out_path, vis)
            print(f"[Check] Already saved:{out_path}")
            idx += 1
        elif key in (27, ord('q')):  # Esc 或 q
            print("[Check] End view.s")
            break
        else:
            # 其他鍵：不存、跳下一張
            idx += 1

    cv2.destroyWindow("Aruco Check")


def get_aruco_dict():
    # 相容不同 OpenCV 版本的取得方式
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_100)


def create_charuco_board(cols, rows, square_len, marker_len, dictionary):
    # A = cv2.aruco
    # # 常見的 pip 版（帶 contrib）
    # if hasattr(A, "CharucoBoard_create"):
    #     print("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")
    #     return A.CharucoBoard_create(
    #         squaresX=cols,
    #         squaresY=rows,
    #         squareLength=float(square_len),
    #         markerLength=float(marker_len),
    #         dictionary=dictionary
    #     )
    # # 有些發行版用類別的 .create() 工廠法
    # # if hasattr(A, "CharucoBoard") and hasattr(A.CharucoBoard, "create"):
    # #     print("-------------------------------------")
    # #     return A.CharucoBoard.create(
    # #         cols, rows, float(square_len), float(marker_len), dictionary
    # #     )
    # if hasattr(A, "CharucoBoard"):
    #     print("-------------------------------------")
    #     # return A.CharucoBoard(
    #     #     cols, rows, float(square_len), float(marker_len), dictionary
    #     # )
    #     return A.CharucoBoard(
    #         size=(cols, rows), 
    #         squareLength=float(square_len), 
    #         markerLength=float(marker_len), 
    #         dictionary = dictionary
    #     )

    # # 到這邊代表你的 OpenCV 架構真的缺 Charuco（雖有 aruco）
    # raise RuntimeError(
    #     "OpenCV currently lacks a Charuco interface."
    # )
    try:
        return cv2.aruco.CharucoBoard(
            (int(cols), int(rows)),
            float(square_len),
            float(marker_len),
            dictionary
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to create CharucoBoard. Your OpenCV build may be incomplete: {e}"
        )

def is_blurry(gray, thresh_var=VAR_MIN_LAPLACIAN):
    """用 Laplacian 變異數簡單判斷是否過模糊。回傳 True 表示模糊（要剔除）。"""
    try:
        v = cv2.Laplacian(gray, cv2.CV_64F).var()
    except Exception:
        return False  # 萬一 OpenCV 缺算子，不要擋流程
    return v < thresh_var

def board_spread_score(ch_corners, image_size):
    """
    估算角點分布在畫面中的佔比（0~1）。越大越好，代表板子夠大、分布夠廣。
    ch_corners: (N, 1, 2)
    image_size: (w, h)
    """
    if ch_corners is None or len(ch_corners) == 0:
        return 0.0
    w, h = image_size
    xs = ch_corners[:, 0, 0]
    ys = ch_corners[:, 0, 1]
    spread_x = (xs.max() - xs.min()) / max(1.0, float(w))
    spread_y = (ys.max() - ys.min()) / max(1.0, float(h))
    return max(0.0, min(1.0, 0.5 * (spread_x + spread_y)))



def capture_with_realsense(num_images: int, width: int, height: int, fps: int, save_dir: str) -> int:
    """開 RealSense 預覽，按 Enter 存圖，拍滿 num_images 後離開。"""
    ensure_dir(save_dir)

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    profile = pipeline.start(cfg)
    print(f"[Capture] RealSense Started:{width}x{height}@{fps}")

    cv2.namedWindow("preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("preview", 1280, 720)

    count = 0
    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            frame = np.asanyarray(color_frame.get_data())

            # 畫面上疊字提示
            info = f"Enter: Save ({count}/{num_images}) | Esc/q: Quit"
            cv2.putText(frame, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("preview", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 13:  # Enter
                count += 1
                out_path = os.path.join(save_dir, f"camera-pic-of-charucoboard-{count}.jpg")
                cv2.imwrite(out_path, frame)
                print(f"[Capture] Saved：{out_path}  ({count}/{num_images})")
                if count >= num_images:
                    print("[Capture] The number of images reaches the standard and calibration begins…")
                    break
            elif key in (27, ord('q')):  # Esc 或 'q'
                print("[Capture] User aborted the retrieval.")
                break
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
        print("[Capture] RealSense Closed.")

    return count

def debug_draw_board(board, width_px=1000, margin=20, border_bits=1):
    # 取得 (cols, rows)
    cols, rows = board.getChessboardSize()

    # 根據比例算高度
    height_px = int(width_px * rows / cols)

    # 這裡要傳四個參數
    img = cv2.aruco.drawPlanarBoard(board, (width_px, height_px), margin, border_bits)

    cv2.imshow("Charuco Board Preview", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def calibrate_from_folder(pic_dir: str,
                          cols: int,
                          rows: int,
                          square_len_m: float,
                          marker_len_m: float,
                          min_corners: int,
                          out_root: str) -> None:
    """從 pic_dir 讀取影像 → Charuco 校正 → 輸出 .ini 。"""
    images = sorted(glob.glob(os.path.join(pic_dir, "camera-pic-of-charucoboard-*.jpg")))
    total_images = len(images)
    if total_images == 0:
        print("[Calib] No images found for calibration.")
        sys.exit(1)

    print(f"[Calib] Found {total_images} images. Detecting Charuco corners and filtering invalid ones...")

    aruco_dict = get_aruco_dict()
    board = create_charuco_board(cols, rows, square_len_m, marker_len_m, aruco_dict)
    size = board.getChessboardSize()
    cols, rows = size

    # debug_draw_board(board, width_px=1280)

    all_corners = []
    all_ids = []
    image_size = None

    used = 0
    rejected_breakdown = {
        "read_fail": 0,
        "no_aruco": 0,
        "low_corners": 0,
        "blurry": 0,
        "low_spread": 0,
    }
    for path in images:
        img = cv2.imread(path)
        base = os.path.basename(path)
        if img is None:
            print(f"[Calib] Unable to read image:{path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict)

        # 若沒偵測到任何 ArUco，就略過這張
        if ids is None or len(ids) == 0:
            base = os.path.basename(path)
            print(f"[Calib] ArUco not detected -> Skip:{base}")
            rejected_breakdown["no_aruco"] += 1
            continue

        resp, ch_corners, ch_ids = cv2.aruco.interpolateCornersCharuco(
            markerCorners=corners, markerIds=ids, image=gray, board=board
        )
        # print(resp)
        # print(ch_corners)
        # print(f"ArUco markers found: {len(ids)}")

        # if resp is None or resp < min_corners:
        #     print(f"[Calib] Too few Charuco corners (resp={resp}, need ≥{min_corners}) -> Skip: {base}")
        #     rejected_breakdown["low_corners"] += 1
        #     continue

        # if is_blurry(gray, VAR_MIN_LAPLACIAN):
        #     print(f"[Calib] Image too blurry (LapVar<{VAR_MIN_LAPLACIAN}) -> Skip: {base}")
        #     rejected_breakdown["blurry"] += 1
        #     continue

        img_size = gray.shape[::-1]
        spread = board_spread_score(ch_corners, img_size)
        # if spread < SPREAD_MIN_FRACTION:
        #     print(f"[Calib] Board coverage too small (spread={spread:.2f} < {SPREAD_MIN_FRACTION}) -> Skip: {base}")
        #     rejected_breakdown["low_spread"] += 1
        #     continue

        all_corners.append(ch_corners)
        all_ids.append(ch_ids)
        used += 1
        if image_size is None:
            image_size = img_size

    if image_size is None or used < MIN_VALID_IMAGES:
        rejected_total = total_images - used
        print(f"[Calib] Not enough valid images: {used} (need ≥{MIN_VALID_IMAGES}).")
        print("[Calib] Rejection breakdown:", rejected_breakdown)
        sys.exit(1)

    print(f"[Calib] Start calibration: using {used} valid images, imageSize={image_size}")
    rms, K, D, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        charucoCorners=all_corners,
        charucoIds=all_ids,
        board=board,
        imageSize=image_size,
        cameraMatrix=None,
        distCoeffs=None
    )

    print("========== Calibration Result ==========")
    print(f"RMS reprojection error: {rms}")
    print("Camera Matrix K:\n", K)
    print("Distortion Coefficients [k1, k2, p1, p2, k3, ...]:\n", D.ravel())
    print("========================================")

    # 輸出 INI
    ensure_dir(out_root)
    ini_path = os.path.join(out_root, INI_FILENAME)
    cfg = configparser.ConfigParser()
    cfg.optionxform = str

    # Distortion：沿用原始命名（t1= p1, t2= p2）
    d = D.ravel().tolist()
    while len(d) < 5:
        d.append(0.0)
    cfg.add_section("Distortion")
    cfg.set("Distortion", "k1", str(d[0]))
    cfg.set("Distortion", "k2", str(d[1]))
    cfg.set("Distortion", "t1", str(d[2]))  # p1
    cfg.set("Distortion", "t2", str(d[3]))  # p2
    cfg.set("Distortion", "k3", str(d[4]))

    cfg.add_section("Intrinsic")
    for r in range(3):
        for c in range(3):
            cfg.set("Intrinsic", f"{r}_{c}", str(K[r, c]))

    with open(ini_path, "w") as f:
        cfg.write(f)

    print(f"[Output] Intrinsics/distortion written to: {ini_path}")

    rejected_total = sum(rejected_breakdown.values())
    summary = {
        "total_images": total_images,
        "used": used,
        "rejected_total": rejected_total,
        "rejected_breakdown": rejected_breakdown,
        "image_size": image_size,
        "rms": float(rms),
        "ini_path": ini_path,
    }
    return summary


def main():
    # 1) 先擷取影像（Enter 存、Esc/q 結束；拍滿 NUM_IMAGES 自動關閉）
    ensure_dir(OUT_ROOT)
    ensure_dir(PIC_DIR)

    got = capture_with_realsense(NUM_IMAGES, WIDTH, HEIGHT, FPS, PIC_DIR)

    # 最低拍攝張數門檻：不足就不進行校正，避免「資料太少硬算」
    if got < MIN_SHOTS_TO_CALIB:
        print(f"[Main] Got {got} shots (< {MIN_SHOTS_TO_CALIB}), the number is too few, no correction will be performed. Please take a few more pictures.")
        sys.exit(1)

    # 2) 檢視所有拍攝照片的 ArUco 偵測（新增）
    review_and_save_aruco(PIC_DIR, ARUCO_CHECK_DIR)

    # 3) 自動開始校正
    summary = calibrate_from_folder(
        PIC_DIR,
        CHARUCO_COLS,
        CHARUCO_ROWS,
        SQUARE_LEN_M,
        MARKER_LEN_M,
        MIN_CORNERS_PER_IMAGE,
        OUT_ROOT
    )

    # print("\nDone!\n- Image:{}/\n- Internal Parameters/Distortion:{}/{}\n- Complete Results: {}/{}\n".format(
    #     PIC_DIR, OUT_ROOT, INI_FILENAME
    # ))

    # 4) 結束統計輸出（你要的「共拍了幾張、用了幾張、不合格幾張與原因」）
    print("\n========== Calibration Summary ==========")
    print(f"Total captured images     : {summary['total_images']}")
    print(f"Images used for calibration: {summary['used']}")
    print(f"Rejected images           : {summary['rejected_total']}")
    print("Rejection breakdown:")
    for k, v in summary['rejected_breakdown'].items():
        print(f"  - {k:12s}: {v}")
    print(f"Image size                : {summary['image_size']}")
    print(f"RMS reprojection error    : {summary['rms']:.6f}")
    print(f"INI output file           : {summary['ini_path']}")
    print("=========================================\n")

    print("Done!")
    print(f"- Image folder              : {PIC_DIR}")
    print(f"- Intrinsics/Distortion INI : {OUT_ROOT}/{INI_FILENAME}")


if __name__ == "__main__":
    # 確認 OpenCV 有 aruco 模組
    if not hasattr(cv2, "aruco"):
        print("Requires OpenCV-Contrib(cv2.aruco).Please install: pip install opencv-contrib-python")
        sys.exit(1)
    main()
