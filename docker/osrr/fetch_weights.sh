#!/usr/bin/env bash
# BEVFusion's public weights, from the links in the README of mit-han-lab/bevfusion.
# (tools/download_pretrained.sh points to bevfusion.mit.edu, which now returns a web page.)
set -euo pipefail
out=${1:?usage: fetch_weights.sh <folder>}
mkdir -p "$out"
base=https://www.dropbox.com/scl/fi
get() {
    curl -fL --retry 10 --retry-delay 5 -C - -o "$out/$1" "$base/$2&dl=1"
}
get camera-only-seg.pth "cwpcu80n0shmwraegi6z4/camera-only-seg.pth?rlkey=l60kdaz19fq3gwocsjk09e60z"
get bevfusion-seg.pth "8lgd1hkod2a15mwry0fvd/bevfusion-seg.pth?rlkey=2tmgw7mcrlwy9qoqeui63tay9"
get swint-nuimages-pretrained.pth "f3e67wgn2omoftah4ceri/swint-nuimages-pretrained.pth?rlkey=k9kafympye80b3b1quutti4yq"
(cd "$out" && sha256sum -c - <<'SUMS'
bd499858b85ca7219ec05877f8f7789e21798b2f2fae748358d941b2b8788521  camera-only-seg.pth
4c049b596c23f81227ae139cac09914cc3a45474f4861134817233236d37c9ac  bevfusion-seg.pth
cc8189aa34e2d743e26b1e3d0c8d6c18768d87561d404f0f82b282c2d178810f  swint-nuimages-pretrained.pth
SUMS
)
