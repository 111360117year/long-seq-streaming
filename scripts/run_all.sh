#!/usr/bin/env bash
# The whole pipeline with the settings used for the reported results.  One GPU job at a time; finished sequences are skipped.
#   DATA=data CACHE=cache OMEGA_REPO=repos/omega OMEGA_CKPT=ckpt/vggt_omega.pt DA3_REPO=repos/da3 VGGT_LONG_ROOT=repos/VGGT-Long bash scripts/run_all.sh
set -u
DATA=${DATA:-data}; CACHE=${CACHE:-cache}; ROT=${ROT:-rot}; PY=${PY:-python}
FLAGS="--omega_repo ${OMEGA_REPO:-repos/omega} --omega_ckpt ${OMEGA_CKPT:-ckpt/vggt_omega.pt} --da3_repo ${DA3_REPO:-repos/da3} \
 --res 416 --window 10 --recent 1 --kf_store 30 --map --map_dist 2.0 --map_deg 5 --map_cov 0.3 --map_range 140 \
 --loop --loop_pos --loop_pos_fallback --tok --tok_ref --tok_grid 8 16"

for st in kitti vbr tartanair_v2 tartanair_heldout; do
  extra=""; case $st in kitti|vbr) extra="--depth";; esac
  for s in $(ls "$DATA/$st"); do
    out="$CACHE/$st/$s.npz"; [ -s "$out" ] && continue
    $PY src/run_streaming.py --seq "$DATA/$st/$s" --out "$out" $FLAGS $extra || echo "failed: $st/$s"
  done
done

$PY src/diagnose_rotation.py "$CACHE/kitti/*.npz" "$CACHE/vbr/*.npz"
$PY src/eval_window.py --run win30="$CACHE" --sets kitti vbr --out results/window.json
$PY src/train_rotation.py --root "$CACHE" --out "$ROT" --runs full:cross:0
$PY src/eval_system.py --root "$CACHE" --rot_dir "$ROT/full" --out results/system.json --sets kitti vbr
$PY src/eval_depth.py "$CACHE" results/depth.json --rot_dir "$ROT/full" kitti vbr
