# -*- coding: utf-8 -*-
"""VBR (ROS1 bags) -> bench layout (CPU). Left camera, every `--stride`-th image:
  debayered, undistorted pinhole image   NNNNN_rgb.jpg  (832x420)
  camera-to-world from the ground truth (base = lidar frame), interpolated to the image time   NNNNN_cam.npz
  Ouster points moved to the image time with the ground truth and projected -> sparse z-depth   NNNNN_depth (npy, 210x416)
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation as Rot, Slerp

OUT_W, OUT_H = 832, 420
DEP_W, DEP_H = 416, 210


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of one sequence (bags, *_gt.txt, vbr_calib.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if (out / "depth_meta.json").is_file():
        print("done already", out.name); return
    out.mkdir(parents=True, exist_ok=True)
    cal = yaml.safe_load((src / "vbr_calib.yaml").read_text())["cam_l"]
    fx, fy, cx, cy = cal["intrinsics"]; W0, H0 = cal["resolution"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); D = np.array(cal["distortion_coeffs"], float)
    T_b_cam = np.array(cal["T_b"], float)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), K, (W0, H0), cv2.CV_16SC2)
    sx, sy = DEP_W / W0, DEP_H / H0
    gt = np.loadtxt(next(src.glob("*_gt.txt")))
    slerp = Slerp(gt[:, 0], Rot.from_quat(gt[:, 4:8]))
    def pose(t):
        T = np.eye(4); T[:3, :3] = slerp([t]).as_matrix()[0]; T[:3, 3] = [np.interp(t, gt[:, 0], gt[:, k]) for k in (1, 2, 3)]
        return T
    n = n_dep = seen = 0
    cloud = None
    bags = sorted(src.glob("*.bag"))
    with AnyReader(bags) as r:
        conns = [c for c in r.connections if c.topic in ("/camera_left/image_raw", "/ouster/points")]
        for c, ts, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype); t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if c.topic == "/ouster/points":
                cloud = (t, m.data, m.point_step); continue
            seen += 1
            if (seen - 1) % args.stride or not (gt[0, 0] <= t <= gt[-1, 0]):
                continue
            bay = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width)
            img = cv2.remap(cv2.cvtColor(bay, cv2.COLOR_BayerBG2BGR), m1, m2, cv2.INTER_LINEAR)
            cv2.imwrite(str(out / f"{n:05d}_rgb.jpg"), cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
            T_w_cam = pose(t) @ T_b_cam
            np.savez(out / f"{n:05d}_cam.npz", camera_pose=T_w_cam, timestamp=t)
            if cloud is not None and abs(cloud[0] - t) < 0.06 and gt[0, 0] <= cloud[0] <= gt[-1, 0]:
                a = np.frombuffer(cloud[1], np.uint8).reshape(-1, cloud[2])[:, :12].copy().view(np.float32).reshape(-1, 3).astype(np.float64)
                a = a[np.isfinite(a).all(1) & (np.linalg.norm(a, axis=1) > 0.8)]
                M = np.linalg.inv(T_w_cam) @ pose(cloud[0])
                p = a @ M[:3, :3].T + M[:3, 3]
                p = p[p[:, 2] > 0.5]
                u = np.round((fx * p[:, 0] / p[:, 2] + cx) * sx - 0.5).astype(int); v = np.round((fy * p[:, 1] / p[:, 2] + cy) * sy - 0.5).astype(int)
                ok = (u >= 0) & (u < DEP_W) & (v >= 0) & (v < DEP_H)
                if ok.sum() > 50:
                    o = np.argsort(-p[ok, 2]); g = np.zeros((DEP_H, DEP_W), np.float32)
                    g[v[ok][o], u[ok][o]] = p[ok, 2][o]
                    with open(out / f"{n:05d}_depth", "wb") as f:
                        np.save(f, g)
                    n_dep += 1
            n += 1
            if n % 500 == 0:
                print(out.name, n, "frames", n_dep, "with depth", flush=True)
            if args.limit and n >= args.limit:
                break
    if not args.limit:
        json.dump({"kind": "npy", "max_depth": 80.0, "frames_with_depth": n_dep, "frames": n, "source_fps": 20.0 / args.stride,
                   "note": "left camera debayered and undistorted; sparse Ouster z-depth moved to the image time with the ground truth"}, open(out / "depth_meta.json", "w"))
    print(f"{out.name}: {n} frames, {n_dep} with depth", flush=True)


if __name__ == "__main__":
    main()
