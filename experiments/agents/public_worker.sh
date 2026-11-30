#!/usr/bin/env bash
# Invoke from the GeoT root with the pinned KernelAgent checkout, fit task root,
# local Hugging Face snapshot and a new output directory as arguments.
set -eu
ka=$(realpath "$1")
tasks=$(realpath "$2")
snapshot=$(realpath "$3")
out=$(realpath -m "$4")
task=${5:-products_spmm}
seed=spmm_seed
if [ "$task" = chat_decode ]; then seed=decode_seed; fi
if [ "$task" = chat_moe ]; then seed=moe_seed; fi
lease=${GEOT_GPU_LOCK:-"$PWD/results/public-gpu.lock"}
touch "$lease"
mkdir "$out"
mkdir "$out/home"
git -C "$ka" rev-parse HEAD > "$out/upstream_revision"
basename "$snapshot" > "$out/model_revision"
scripts=$(realpath experiments/agents)
prefix=$(python -c 'import os,sys;print(os.path.realpath(sys.prefix))')
# Mount resolved snapshot files individually so the model has no dependency on an
# ambient HF cache. The agent sees the public code, fit fixtures, and writable run.
bindings=()
for path in "$snapshot"/*; do
  if [ -f "$path" ]; then bindings+=(--ro-bind "$(realpath "$path")" "/snapshot/$(basename "$path")"); fi
done
devices=()
for path in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
  if [ -e "$path" ]; then devices+=(--dev-bind "$path" "$path"); fi
done
exec bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --proc /proc --dev /dev --tmpfs /dev/shm "${devices[@]}" --ro-bind /sys /sys \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives \
  --ro-bind "$prefix" /opt/python --ro-bind "$ka" /agent --ro-bind "$scripts" /scripts \
  --ro-bind "$tasks/$task" "/source/tasks/$task" --ro-bind "$scripts/$seed/kernel.py" /source/seed/seed_kernel.py --bind "$lease" /source/gpu.lock --ro-bind "$scripts/$seed" /source/commonseed \
  "${bindings[@]}" --bind "$out" /output --tmpfs /tmp --chdir /output \
  --setenv HOME /output/home --setenv PATH /opt/python/bin:/usr/bin --setenv PYTHONPATH /agent:/source/commonseed \
  --setenv HF_HUB_OFFLINE 1 --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 \
  --setenv TOKENIZERS_PARALLELISM false --setenv CUDA_VISIBLE_DEVICES 0 \
  --setenv GEOT_TASK "$task" --setenv GEOT_MODEL "${GEOT_MODEL:-Qwen2.5-Coder-7B-Instruct}" \
  --setenv GEOT_INFERENCE_DEVICE "${GEOT_INFERENCE_DEVICE:-cpu}" /opt/python/bin/python /scripts/kernelagent_source.py
