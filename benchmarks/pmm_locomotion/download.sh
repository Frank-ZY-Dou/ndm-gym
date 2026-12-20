#!/bin/bash
# PMM's released real-time locomotion (https://github.com/physicalizing/PMM, MIT, the PMM authors) for
# benchmarks/pmm_locomotion: check out the submodule third_party/pmm at the commit this repository pins and check the files
# the benchmark reads against the SHA-256 sums below (the ONNX export of its web demo: the generator, ours and the baseline,
# the tracking policy, the learned world model, the standing start; Geno's MJCF; the paper's routes; the browser's golden
# run). PMM keeps that export in its repository (demo/loco/data/pmm/, 53 MB); its Hugging Face repository
# (ANONYMOUS5u439/PMM) holds the PyTorch checkpoints of its GPU training and evaluation, which the CPU loop does not read.
# Usage: benchmarks/pmm_locomotion/download.sh
set -euo pipefail
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }
cd "$(dirname "$0")/../.."
REV=ca151a70456788d8e76bd72e29ecd202d8f91d90
sums() {
  cat <<'SHA256'
542d1c6e4bdf7a66e32477a331bca1e762017b70599015062d40db3cd2242030  third_party/pmm/demo/loco/data/pmm/g_ours.onnx.gz
83771e4ac45a8bd6338f382a4bfe6cb3f7b3737dc11be01d2dbcc85c144b9566  third_party/pmm/demo/loco/data/pmm/g_base.onnx.gz
7b6bcd3717a698dc54bd1460cb38d9adf5fa815bd10258878a43172e185175fa  third_party/pmm/demo/loco/data/pmm/pi.onnx.gz
e1aebfaf8bc9d883793884b2017696dc8c68484522390ff7cebdd6c746fdb6d9  third_party/pmm/demo/loco/data/pmm/wm.onnx.gz
a11e699b8f5d2ae7f094d8369a33063cd93819785d4f2270a018a6b3cf9a9491  third_party/pmm/demo/loco/data/pmm/meta.json
4befbf88f9942a910af480ace98d726f3ba2a54f1d721ee473b8aed7deeed450  third_party/pmm/demo/loco/data/pmm/start.bin
9d4662ffd6fd3e35ed678ad28d62f43b259bcb63230a774305f227cff0ca8bdd  third_party/pmm/assets/geno.xml
96ae5a2766a2c4de577b0fa2b1c37aad827f0f786876261976158c326bba459d  third_party/pmm/assets/geno_scene.xml
74f0f96e6672b6b755eac8aa168c7b069ea0fc58374dd27392c7077685373b3b  third_party/pmm/inference/test/golden_web.npz
f79253977d7e186f82aaf4272d13522e0da438f2c36478f791e53601fa6f16af  third_party/pmm/eval/routes/bench_s2000.npz
7672661ba21282c18453fa08e6fe7aac9651a587fb77f5912b2cf6d0cbbc9d30  third_party/pmm/eval/routes/bench_s2001.npz
ddcfbb6242e20f44914efa48dcfe0f0a8247a143b9792ff9b675e28411cda550  third_party/pmm/eval/routes/bench_s2002.npz
SHA256
}
pinned=$(git ls-files -s third_party/pmm | awk '{print $2}')
[ "$pinned" = "$REV" ] || { echo "this checkout pins third_party/pmm at '$pinned', the script at $REV" >&2; exit 1; }
git submodule update --init --checkout third_party/pmm  # .gitmodules sets update = none: git clone --recursive leaves PMM out
have=$(git -C third_party/pmm rev-parse HEAD)
[ "$have" = "$REV" ] || { echo "third_party/pmm is at $have, expected $REV (git submodule update --checkout third_party/pmm)" >&2; exit 1; }
if command -v sha256sum > /dev/null; then
  sums | sha256sum --quiet --strict -c -
else
  sums | shasum -a 256 --quiet --strict -c -
fi
echo "third_party/pmm at $REV: $(sums | grep -c .) files, SHA-256 checked"
