#!/usr/bin/env bash
# One-command proof: regenerate fixtures, run pure-Blood tests, replay every cassette,
# judge against pinned Python oracles, and run the standalone Blood example.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
py="${PYTHON_BIN:-reference/.venv/bin/python}"
py_torch="${TORCH_PYTHON_BIN:-reference/.venv-torch/bin/python}"
py_frame="${FRAME_PYTHON_BIN:-reference/.venv-frame/bin/python}"
py_sm="${STATSMODELS_PYTHON_BIN:-reference/.venv-statsmodels/bin/python}"
py_va="${VISION_AUDIO_PYTHON_BIN:-reference/.venv-vision-audio/bin/python}"

if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi
if [ ! -x "$py" ]; then
  echo "reference venv not found at $py; follow reference/README.md setup" >&2
  exit 1
fi

mkdir -p artifacts

echo "[1/7] Regenerate oracle fixtures where the dev environments are installed"
"$py" reference/oracles/gen_all.py >/dev/null
if [ -x "$py_torch" ]; then "$py_torch" reference/oracles/gen_torch.py; else echo "  skip torch fixtures: $py_torch not installed"; fi
if [ -x "$py_frame" ]; then "$py_frame" reference/oracles/gen_frame.py; else echo "  skip frame fixtures: $py_frame not installed"; fi
"$py" reference/oracles/gen_ml_wave2.py >/dev/null
"$py" reference/oracles/gen_ml_wave3.py >/dev/null
if [ -x "$py_sm" ]; then "$py_sm" reference/oracles/gen_statsmodels.py; else echo "  skip statsmodels fixtures: $py_sm not installed"; fi
if [ -x "$py_va" ]; then "$py_va" reference/oracles/gen_vision.py; else echo "  skip vision fixtures: $py_va not installed"; fi
if [ -x "$py_va" ]; then "$py_va" reference/oracles/gen_audio.py; else echo "  skip audio fixtures: $py_va not installed"; fi
if [ -x "$py_torch" ] && [ -x "$py_frame" ] && [ -x "$py_sm" ] && [ -x "$py_va" ] && [ "$py" = "$py_torch" ]; then
  "$py" reference/oracles/gen_p1_v2.py >/dev/null
  "$py" reference/oracles/gen_p2_v2.py >/dev/null
else
  "$py" reference/oracles/gen_p1_v2.py --stage1-only >/dev/null
  "$py" reference/oracles/gen_p2_v2.py --stage1-only >/dev/null
fi
if [ -x "$py_torch" ]; then "$py_torch" reference/oracles/gen_p6_llm_tok.py >/dev/null; else echo "  skip p6 llm/tokenizer fixtures: $py_torch not installed"; fi
"$py" reference/check_fixtures.py --skip-venv-versions | tail -n 3

echo "[2/7] Emit pure-Blood conformance cases from the fixtures"
"$py" reference/oracles/emit_blood_conformance.py

echo "[3/7] Fetch verified official .Blood dependencies, check, and test in a fresh isolated store"
fstype="$(stat -f -c %T "$root" 2>/dev/null || echo unknown)"
if [[ "$root" == /mnt/* ]] || [[ "$fstype" == "v9fs" ]] || [[ "$fstype" == "9p" ]] || [[ "$fstype" == "fuseblk" ]] || [[ "$fstype" == "msdos" ]] || [[ "$fstype" == "drvfs" ]]; then
  work_dir="${BML_E2E_STAGE_DIR:-/tmp/bml-e2e-ws}"
  echo "  staging workspace on native ext4 ($work_dir) because $root is on $fstype"
  mkdir -p "$work_dir"
  rm -rf "$work_dir/packages" "$work_dir/benchmarks" "$work_dir/datasets" "$work_dir/artifacts"
  cp "$root/workspace.blood" "$root/package.lock" "$work_dir/"
  if [ -f "$root/blood-lint.json" ]; then cp "$root/blood-lint.json" "$work_dir/"; fi
  cp -r "$root/packages" "$work_dir/packages"
  cp -r "$root/benchmarks" "$work_dir/benchmarks"
  cp -r "$root/datasets" "$work_dir/datasets"
  mkdir -p "$work_dir/artifacts"
else
  work_dir="$root"
fi

cd "$work_dir"
"$blood" pkg fetch
rm -rf /tmp/bml-proof-db
BLOOD_NO_VERDICT_CACHE=1 "$blood" --db /tmp/bml-proof-db check
BLOOD_NO_VERDICT_CACHE=1 "$blood" --db /tmp/bml-proof-db test

echo "[4/7] Build and run the pure-Blood conformance binary"
BLOOD_NO_VERDICT_CACHE=1 "$blood" --db /tmp/bml-proof-db build bml.conformance.main -o "$work_dir/artifacts/bml-conformance"
if [ "$work_dir" != "$root" ]; then
  cp -p "$work_dir/artifacts/bml-conformance" "$root/artifacts/bml-conformance"
fi
cd "$root"
artifacts/bml-conformance stage1-actual.json

echo "[5/7] Judge Blood actuals against the pinned Python oracle fixtures"
"$py" reference/judge.py --fixtures reference/fixtures --actual stage1-actual.json --json-report artifacts/stage1-judge-report.json --quiet

echo "[6/7] Build and run the standalone Blood example"
cd "$work_dir"
BLOOD_NO_VERDICT_CACHE=1 "$blood" --db /tmp/bml-proof-db build bml.examples.main -o "$work_dir/artifacts/bml-examples"
if [ "$work_dir" != "$root" ]; then
  cp -p "$work_dir/artifacts/bml-examples" "$root/artifacts/bml-examples"
fi
cd "$root"
artifacts/bml-examples

echo "[7/7] Proof complete"
echo "Report: artifacts/stage1-judge-report.json"
