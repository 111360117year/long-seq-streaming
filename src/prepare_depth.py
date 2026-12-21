#!/usr/bin/env python
"""Attach ground-truth depth to the bench layout and build the TartanAir V2 bench.

For every frame  <seq>/<id>_rgb.jpg  this adds  <seq>/<id>_depth  (symlink to the original depth file)
and one  <seq>/depth_meta.json  describing how to decode it:
  tum16        16-bit PNG, metres = value / 5000          (TUM RGB-D, Bonn RGB-D dynamic)
  npy          float32 .npy in metres                      (TartanAir v1)
  ta2png       float32 packed in a 4-channel PNG, metres   (TartanAir V2)
  kitti_lidar  velodyne .bin, projected with P2 * Tr       (KITTI odometry; sparse)
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def frames(seq_dir):
    return sorted(glob.glob(os.path.join(seq_dir, "*_rgb.jpg")))


def write_meta(seq_dir, meta, n_ok, n_all):
    meta["frames_with_depth"] = n_ok
    json.dump(meta, open(os.path.join(seq_dir, "depth_meta.json"), "w"))
    print(f"{seq_dir}: depth for {n_ok}/{n_all} frames ({meta['kind']})")


def do_tum(bench, raw, max_dt):
    for seq_dir in sorted(glob.glob(os.path.join(bench, "*"))):
        fs = frames(seq_dir)
        src_dir = os.path.dirname(os.path.dirname(os.path.realpath(fs[0])))
        rows = [l.split() for l in open(os.path.join(src_dir, "depth.txt")) if l.strip() and not l.startswith("#")]
        stamps = np.array([float(r[0]) for r in rows])
        ok = 0
        for f in fs:
            t = float(os.path.splitext(os.path.basename(os.path.realpath(f)))[0])
            k = int(np.argmin(np.abs(stamps - t)))
            dst = f.replace("_rgb.jpg", "_depth")
            if abs(stamps[k] - t) <= max_dt:
                link(os.path.join(src_dir, rows[k][1]), dst); ok += 1
            elif os.path.lexists(dst):
                os.remove(dst)
        write_meta(seq_dir, {"kind": "tum16", "max_depth": 10.0}, ok, len(fs))


def do_tartanair_v1(bench):
    for seq_dir in sorted(glob.glob(os.path.join(bench, "*"))):
        fs, ok = frames(seq_dir), 0
        for f in fs:
            img = os.path.realpath(f)
            dep = img.replace("image_left", "depth_left").replace("_left.png", "_left_depth.npy")
            if os.path.isfile(dep):
                link(dep, f.replace("_rgb.jpg", "_depth")); ok += 1
        write_meta(seq_dir, {"kind": "npy", "max_depth": 200.0}, ok, len(fs))


def do_tartanair_v2(src, out, envs):
    # same NED -> camera axis change as prepare_bench.py
    S = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    envs = envs or sorted(os.path.basename(d) for d in glob.glob(os.path.join(src, "*")) if os.path.isdir(d))
    for env in envs:
        for d in sorted(glob.glob(os.path.join(src, env, "Data_easy", "P*"))):
            imgs = sorted(glob.glob(os.path.join(d, "image_lcam_front", "*.png")))
            pose_file = os.path.join(d, "pose_lcam_front.txt")
            if not imgs or not os.path.isfile(pose_file):
                continue
            P = np.loadtxt(pose_file)
            seq_dir = os.path.join(out, f"{env}_{os.path.basename(d)}")
            os.makedirs(seq_dir, exist_ok=True)
            ok = 0
            for i, p in enumerate(imgs):
                k = int(os.path.basename(p).split("_")[0])
                T = np.eye(4); T[:3, :3] = Rotation.from_quat(P[k][3:7]).as_matrix(); T[:3, 3] = P[k][:3]
                link(p, os.path.join(seq_dir, f"{i:05d}_rgb.jpg"))
                np.savez(os.path.join(seq_dir, f"{i:05d}_cam.npz"), camera_pose=(S @ T @ S.T).astype(np.float32))
                dep = p.replace("image_lcam_front", "depth_lcam_front").replace("_lcam_front.png", "_lcam_front_depth.png")
                if os.path.isfile(dep):
                    link(dep, os.path.join(seq_dir, f"{i:05d}_depth")); ok += 1
            write_meta(seq_dir, {"kind": "ta2png", "max_depth": 200.0}, ok, len(imgs))


def do_kitti(bench, raw):
    for seq_dir in sorted(glob.glob(os.path.join(bench, "*"))):
        seq = os.path.basename(seq_dir)
        calib = {}
        for line in open(os.path.join(raw, "sequences", seq, "calib.txt")):
            k, v = line.split(":", 1)
            calib[k.strip()] = [float(x) for x in v.split()]
        fs, ok = frames(seq_dir), 0
        for f in fs:
            stem = os.path.splitext(os.path.basename(os.path.realpath(f)))[0]
            b = os.path.join(raw, "sequences", seq, "velodyne", stem + ".bin")
            if os.path.isfile(b):
                link(b, f.replace("_rgb.jpg", "_depth")); ok += 1
        write_meta(seq_dir, {"kind": "kitti_lidar", "max_depth": 80.0, "P2": calib["P2"], "Tr": calib["Tr"]},
                   ok, len(fs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", required=True, choices=["tum", "tartanair_v1", "tartanair_v2", "kitti"])
    ap.add_argument("--bench", required=True, help="bench folder holding the sequence folders")
    ap.add_argument("--src", default=None, help="raw dataset root (tartanair_v2, kitti)")
    ap.add_argument("--envs", nargs="*", default=None)
    ap.add_argument("--max_dt", type=float, default=0.03)
    a = ap.parse_args()
    if a.format == "tum":
        do_tum(a.bench, a.src, a.max_dt)
    elif a.format == "tartanair_v1":
        do_tartanair_v1(a.bench)
    elif a.format == "tartanair_v2":
        do_tartanair_v2(a.src, a.bench, a.envs)
    else:
        do_kitti(a.bench, a.src)
