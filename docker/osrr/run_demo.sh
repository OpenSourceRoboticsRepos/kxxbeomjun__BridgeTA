#!/usr/bin/env bash
# Prepare inputs, run the original BEVFusion as reference, then run the checks.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${WORK_DIR:-$(mktemp -d)}
cd "$here/../.."
python "$here/make_inputs.py" --work "$work"
PYTHONPATH="$BEVFUSION_DIR" python "$here/reference_student.py" --work "$work"
python "$here/as_released.py" --work "$work"
python "$here/checks.py" --work "$work"
