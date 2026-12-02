#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

COLAB_BIN="${COLAB_BIN:-/Users/ian/.local/bin/colab}"
COLAB_CONFIG="${COLAB_CONFIG:-}"
COLAB_AUTH="${COLAB_AUTH:-}"

GPU="A100"
HIGH_MEM=0
MODE="smoke"
STAGE=""
SESSION=""
CONFIG_PATH="configs/world_model.yaml"
DRIVE_ROOT="/content/drive/MyDrive/cs2rl/stage3"
MIRROR_MODE="auto"
REQUIRE_DRIVE=0
DRIVE_WAIT_SEC=""
LOCAL_MIRROR_DIR=""
MAX_RUNTIME_SEC=""
IDLE_TIMEOUT_SEC=""
KEEP_SESSION=0
DRY_RUN=0

RELEASE=""
MAPS=""
PART=""
MATCH_IDS=""
MAX_WINDOWS=""
WINDOW_FRAMES=""
EVAL_WINDOW_FRAMES="128"
MAX_STEPS=""
EPOCHS=""
BATCH_SIZE=""
NUM_VIEWS=""
SEED=""
DATA_DIR=""
VAL_DATA_DIR=""
EVAL_DATA_DIR=""
CHECKPOINT=""
OUT_JSON=""
RESUME=""
ALLOW_UNSAFE_PICKLE=0

SESSION_CREATED=0
WORK_TMP=""
ACTIVE_CHILD_PID=""

usage() {
    cat <<'EOF'
Usage: scripts/colab_run.sh [OPTIONS]

Wraps google-colab-cli (`COLAB_BIN`, default /Users/ian/.local/bin/colab) to run
Stage 3 cs2rl packing, training, evaluation, and recon Dust II smoke validation on Colab.

Session & Hardware Options:
  --gpu <T4|L4|G4|H100|A100|CPU>  Colab accelerator tier (default: A100)
  --high-mem                      Pass --high-mem to `colab new` (ignored for CPU/L4)
  --session <name>                Colab session name (default: cs2rl-<mode>-<UTC_TS>)
  --keep-session                  Do not run `colab stop` on exit
  --dry-run                       Validate args, print full execution plan, exit 0

Workflow & Mirroring Options:
  --mode <smoke|pack|train|eval>  Execution mode (default: smoke)
  --stage <smoke_recon|stage3a|stage3b_synced|stage3b_unmatched>
                                  Training/eval stage (default: smoke_recon for smoke, stage3a otherwise)
  --config <path>                 Config YAML path relative to repo root (default: configs/world_model.yaml)
  --drive-root <path>             Google Drive mirror root on VM (default: /content/drive/MyDrive/cs2rl/stage3)
  --mirror-mode <auto|drive|download>
                                  Artifact mirror strategy (default: auto)
  --require-drive                 Require mounted Google Drive; reject --mirror-mode download
  --drive-wait-sec <int>          Seconds to poll for manual `colab drivemount` (default: 0 auto, 180 drive)
  --local-mirror-dir <path>       Host directory for `colab download` mirror & upload-on-resume
  --max-runtime-sec <int>         In-VM wall-clock watchdog limit (default: 3600 smoke, 14400 others)
  --idle-timeout-sec <int>        In-VM output-stall watchdog limit (default: 900 smoke, 600 others)

Mode Overrides:
  --release <recon|1k>            Dataset release override
  --maps <list>                   Comma- or space-separated map names (e.g. de_dust2)
  --part <i/n>                    1-based match partition for pack_latents.py
  --match-ids <list>              Comma- or space-separated match IDs
  --max-windows <int>             Max windows override for pack_latents.py
  --window-frames <int>           Training window length override
  --eval-window-frames <int>      Eval contiguous segment length (default: 128)
  --max-steps <int>               Max training steps override
  --epochs <int>                  Training epochs override
  --batch-size <int>              Training batch size override
  --num-views <int>               Number of POV views override
  --seed <int>                    Random seed override
  --data-dir <path>               Remote data directory override
  --val-data-dir <path>           Remote validation data directory override
  --eval-data-dir <path>          Remote eval data directory override
  --checkpoint <path>             Remote checkpoint path override
  --out-json <path>               Remote eval JSON output path override
  --resume <auto|path>            Resume spec (`auto` triggers local mirror upload when present)
  --allow-unsafe-pickle           Pass --allow-unsafe-pickle to Stage 3 loader commands
  -h, --help                      Show this help message and exit
EOF
}

die() {
    echo "[colab_run] ERROR: $*" >&2
    exit 1
}

run_colab() {
    local cmd=("$COLAB_BIN")
    if [[ -n "$COLAB_CONFIG" ]]; then
        cmd+=(--config "$COLAB_CONFIG")
    fi
    if [[ -n "$COLAB_AUTH" ]]; then
        cmd+=(--auth "$COLAB_AUTH")
    fi
    cmd+=("$@")

    "${cmd[@]}" &
    ACTIVE_CHILD_PID=$!
    local rc=0
    wait "$ACTIVE_CHILD_PID" || rc=$?
    ACTIVE_CHILD_PID=""
    return "$rc"
}

run_colab_sync() {
    local cmd=("$COLAB_BIN")
    if [[ -n "$COLAB_CONFIG" ]]; then
        cmd+=(--config "$COLAB_CONFIG")
    fi
    if [[ -n "$COLAB_AUTH" ]]; then
        cmd+=(--auth "$COLAB_AUTH")
    fi
    cmd+=("$@")
    "${cmd[@]}"
}

on_signal() {
    local sig="$1"
    if [[ -n "${ACTIVE_CHILD_PID:-}" ]]; then
        kill -TERM "$ACTIVE_CHILD_PID" 2>/dev/null || true
        wait "$ACTIVE_CHILD_PID" 2>/dev/null || true
        ACTIVE_CHILD_PID=""
    fi
    if [[ "$sig" == "INT" ]]; then
        exit 130
    fi
    exit 143
}

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    if [[ "$DRY_RUN" -eq 0 && "$SESSION_CREATED" -eq 1 && "$KEEP_SESSION" -eq 0 ]]; then
        echo "[colab_run] Stopping Colab session: $SESSION" >&2
        run_colab_sync stop -s "$SESSION" >/dev/null 2>&1 || true
    fi
    if [[ -n "${WORK_TMP:-}" && -d "${WORK_TMP:-}" ]]; then
        rm -rf "$WORK_TMP"
    fi
    exit "$rc"
}

trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap cleanup EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            [[ $# -ge 2 ]] || die "--gpu requires an argument"
            GPU="$2"; shift 2 ;;
        --high-mem)
            HIGH_MEM=1; shift ;;
        --session)
            [[ $# -ge 2 ]] || die "--session requires an argument"
            SESSION="$2"; shift 2 ;;
        --mode)
            [[ $# -ge 2 ]] || die "--mode requires an argument"
            MODE="$2"; shift 2 ;;
        --stage)
            [[ $# -ge 2 ]] || die "--stage requires an argument"
            STAGE="$2"; shift 2 ;;
        --config)
            [[ $# -ge 2 ]] || die "--config requires an argument"
            CONFIG_PATH="$2"; shift 2 ;;
        --drive-root)
            [[ $# -ge 2 ]] || die "--drive-root requires an argument"
            DRIVE_ROOT="$2"; shift 2 ;;
        --mirror-mode)
            [[ $# -ge 2 ]] || die "--mirror-mode requires an argument"
            MIRROR_MODE="$2"; shift 2 ;;
        --require-drive)
            REQUIRE_DRIVE=1; shift ;;
        --drive-wait-sec)
            [[ $# -ge 2 ]] || die "--drive-wait-sec requires an argument"
            DRIVE_WAIT_SEC="$2"; shift 2 ;;
        --local-mirror-dir)
            [[ $# -ge 2 ]] || die "--local-mirror-dir requires an argument"
            LOCAL_MIRROR_DIR="$2"; shift 2 ;;
        --max-runtime-sec)
            [[ $# -ge 2 ]] || die "--max-runtime-sec requires an argument"
            MAX_RUNTIME_SEC="$2"; shift 2 ;;
        --idle-timeout-sec)
            [[ $# -ge 2 ]] || die "--idle-timeout-sec requires an argument"
            IDLE_TIMEOUT_SEC="$2"; shift 2 ;;
        --keep-session)
            KEEP_SESSION=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        --release)
            [[ $# -ge 2 ]] || die "--release requires an argument"
            RELEASE="$2"; shift 2 ;;
        --maps)
            [[ $# -ge 2 ]] || die "--maps requires an argument"
            MAPS="$2"; shift 2 ;;
        --part)
            [[ $# -ge 2 ]] || die "--part requires an argument"
            PART="$2"; shift 2 ;;
        --match-ids)
            [[ $# -ge 2 ]] || die "--match-ids requires an argument"
            MATCH_IDS="$2"; shift 2 ;;
        --max-windows)
            [[ $# -ge 2 ]] || die "--max-windows requires an argument"
            MAX_WINDOWS="$2"; shift 2 ;;
        --window-frames)
            [[ $# -ge 2 ]] || die "--window-frames requires an argument"
            WINDOW_FRAMES="$2"; shift 2 ;;
        --eval-window-frames)
            [[ $# -ge 2 ]] || die "--eval-window-frames requires an argument"
            EVAL_WINDOW_FRAMES="$2"; shift 2 ;;
        --max-steps)
            [[ $# -ge 2 ]] || die "--max-steps requires an argument"
            MAX_STEPS="$2"; shift 2 ;;
        --epochs)
            [[ $# -ge 2 ]] || die "--epochs requires an argument"
            EPOCHS="$2"; shift 2 ;;
        --batch-size)
            [[ $# -ge 2 ]] || die "--batch-size requires an argument"
            BATCH_SIZE="$2"; shift 2 ;;
        --num-views)
            [[ $# -ge 2 ]] || die "--num-views requires an argument"
            NUM_VIEWS="$2"; shift 2 ;;
        --seed)
            [[ $# -ge 2 ]] || die "--seed requires an argument"
            SEED="$2"; shift 2 ;;
        --data-dir)
            [[ $# -ge 2 ]] || die "--data-dir requires an argument"
            DATA_DIR="$2"; shift 2 ;;
        --val-data-dir)
            [[ $# -ge 2 ]] || die "--val-data-dir requires an argument"
            VAL_DATA_DIR="$2"; shift 2 ;;
        --eval-data-dir)
            [[ $# -ge 2 ]] || die "--eval-data-dir requires an argument"
            EVAL_DATA_DIR="$2"; shift 2 ;;
        --checkpoint)
            [[ $# -ge 2 ]] || die "--checkpoint requires an argument"
            CHECKPOINT="$2"; shift 2 ;;
        --out-json)
            [[ $# -ge 2 ]] || die "--out-json requires an argument"
            OUT_JSON="$2"; shift 2 ;;
        --resume)
            [[ $# -ge 2 ]] || die "--resume requires an argument"
            RESUME="$2"; shift 2 ;;
        --allow-unsafe-pickle)
            ALLOW_UNSAFE_PICKLE=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown option: $1 (see --help)" ;;
    esac
done

case "$GPU" in
    T4|L4|G4|H100|A100|CPU) ;;
    *) die "Invalid --gpu '$GPU'. Allowed: T4, L4, G4, H100, A100, CPU" ;;
esac

case "$MODE" in
    smoke|pack|train|eval) ;;
    *) die "Invalid --mode '$MODE'. Allowed: smoke, pack, train, eval" ;;
esac

if [[ -z "$STAGE" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        STAGE="smoke_recon"
    else
        STAGE="stage3a"
    fi
fi

case "$STAGE" in
    smoke_recon|stage3a|stage3b_synced|stage3b_unmatched) ;;
    *) die "Invalid --stage '$STAGE'. Allowed: smoke_recon, stage3a, stage3b_synced, stage3b_unmatched" ;;
esac

case "$MIRROR_MODE" in
    auto|drive|download) ;;
    *) die "Invalid --mirror-mode '$MIRROR_MODE'. Allowed: auto, drive, download" ;;
esac

if [[ "$REQUIRE_DRIVE" -eq 1 ]]; then
    if [[ "$MIRROR_MODE" == "download" ]]; then
        die "--require-drive cannot be combined with --mirror-mode download"
    fi
    MIRROR_MODE="drive"
fi

if [[ -z "$DRIVE_WAIT_SEC" ]]; then
    if [[ "$MIRROR_MODE" == "drive" ]]; then
        DRIVE_WAIT_SEC=180
    else
        DRIVE_WAIT_SEC=0
    fi
fi

if [[ -z "$MAX_RUNTIME_SEC" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        MAX_RUNTIME_SEC=3600
    else
        MAX_RUNTIME_SEC=14400
    fi
fi

if [[ -z "$IDLE_TIMEOUT_SEC" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        IDLE_TIMEOUT_SEC=900
    else
        IDLE_TIMEOUT_SEC=600
    fi
fi

if [[ -z "$SESSION" ]]; then
    SESSION="cs2rl-${MODE}-$(date -u +%Y%m%d_%H%M%S)"
fi

if [[ -z "$LOCAL_MIRROR_DIR" ]]; then
    LOCAL_MIRROR_DIR="${REPO_ROOT}/artifacts/colab_mirror/${SESSION}"
fi

REMOTE_DEVICE="cuda"
if [[ "$GPU" == "CPU" ]]; then
    REMOTE_DEVICE="cpu"
fi

NEW_ARGS=(-s "$SESSION")
if [[ "$GPU" != "CPU" ]]; then
    NEW_ARGS+=(--gpu "$GPU")
    if [[ "$HIGH_MEM" -eq 1 && "$GPU" != "L4" ]]; then
        NEW_ARGS+=(--high-mem)
    fi
fi

HAS_PLAYGROUND=0
if command -v colab-playground >/dev/null 2>&1; then
    HAS_PLAYGROUND=1
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    cat <<EOF
[colab_run] DRY RUN PLAN
  repo_root:        $REPO_ROOT
  colab_bin:        $COLAB_BIN
  colab_playground: $HAS_PLAYGROUND
  session:          $SESSION
  gpu:              $GPU (remote device: $REMOTE_DEVICE)
  mode:             $MODE
  stage:            $STAGE
  config:           $CONFIG_PATH
  mirror_mode:      $MIRROR_MODE (require_drive=$REQUIRE_DRIVE, wait=${DRIVE_WAIT_SEC}s)
  drive_root:       $DRIVE_ROOT
  local_mirror_dir: $LOCAL_MIRROR_DIR
  watchdog:         max_runtime_sec=$MAX_RUNTIME_SEC idle_timeout_sec=$IDLE_TIMEOUT_SEC
  keep_session:     $KEEP_SESSION

Host CLI sequence:
  1. $COLAB_BIN new ${NEW_ARGS[*]}
  2. $COLAB_BIN upload -s $SESSION <tmp>/cs2rl_src.tar.gz /content/cs2rl_src.tar.gz
  3. $COLAB_BIN install -s $SESSION -r $REPO_ROOT/scripts/requirements_colab.txt
  4. $COLAB_BIN install -s $SESSION av duckdb editables einops hatchling huggingface-hub pyarrow timm pyyaml tqdm
  5. $COLAB_BIN exec -s $SESSION --timeout 0 -f <setup.py>
     -> extract /content/cs2rl_src.tar.gz -> /content/cs2rl && pip install --no-deps --no-build-isolation -e /content/cs2rl
  6. $COLAB_BIN exec -s $SESSION -f <probe_drive.py>
     -> if unmounted and drive required: print '$COLAB_BIN drivemount -s $SESSION', poll ${DRIVE_WAIT_SEC}s, else fail hard
     -> if auto and unmounted: switch to download mode
EOF
    if [[ "$MODE" == "smoke" ]]; then
        cat <<EOF
  7. $COLAB_BIN exec -s $SESSION --timeout 0 -f <remote_runner.py> (mode=smoke):
     - python scripts/pack_latents.py --config $CONFIG_PATH --release recon --split train --maps de_dust2 --part 1/3 --multi-pov --max-views 4 --include-depth-masks --window-frames 32 --max-windows 5 --shard-size 4 --vae-backend diffusers --device $REMOTE_DEVICE --cache-dir /content/cs2rl_work/cache --out-dir /content/cs2rl_work/data/smoke_train
     - python scripts/pack_latents.py --config $CONFIG_PATH --release recon --split test --maps de_dust2 --multi-pov --max-views 4 --include-depth-masks --eval-window-frames $EVAL_WINDOW_FRAMES --max-windows 5 --shard-size 2 --vae-backend diffusers --device $REMOTE_DEVICE --cache-dir /content/cs2rl_work/cache --out-dir /content/cs2rl_work/data/smoke_eval
     - python scripts/train_world.py --config $CONFIG_PATH --stage smoke_recon --data-dir /content/cs2rl_work/data/smoke_train --run-dir /content/cs2rl_work/runs/smoke_recon --device $REMOTE_DEVICE --max-steps 500 --log-every 1 --allow-unsafe-pickle (poll metrics.jsonl >= 3 lines -> SIGTERM -> assert clean exit & latest.pt)
     - python scripts/train_world.py --config $CONFIG_PATH --stage smoke_recon --data-dir /content/cs2rl_work/data/smoke_train --run-dir /content/cs2rl_work/runs/smoke_recon --device $REMOTE_DEVICE --resume auto --max-steps <max(40, preempt_step+5)> --log-every 1 --allow-unsafe-pickle
     - python -m cs2rl.eval.offline_world --config $CONFIG_PATH --stage smoke_recon --checkpoint /content/cs2rl_work/runs/smoke_recon/latest.pt --data-dir /content/cs2rl_work/data/smoke_eval --device $REMOTE_DEVICE --vae-backend diffusers --out-json /content/cs2rl_work/runs/smoke_recon/eval_smoke.json --dry-run --allow-unsafe-pickle
EOF
    else
        cat <<EOF
  7. $COLAB_BIN exec -s $SESSION --timeout 0 -f <remote_runner.py> (mode=$MODE, stage=$STAGE)
     - upload-on-resume if local mirror bundle exists and --resume is set
EOF
    fi
    cat <<EOF
  8. Mirror verify:
     - drive mode: verify artifacts under $DRIVE_ROOT
     - download mode: $COLAB_BIN download -s $SESSION /content/cs2rl_mirror_bundle.tar.gz $LOCAL_MIRROR_DIR/cs2rl_mirror_bundle.tar.gz
EOF
    if [[ "$KEEP_SESSION" -eq 0 ]]; then
        echo "  9. $COLAB_BIN stop -s $SESSION"
    else
        echo "  9. --keep-session set; leaving session $SESSION active"
    fi
    exit 0
fi

if [[ ! -x "$COLAB_BIN" ]] && ! command -v "$COLAB_BIN" >/dev/null 2>&1; then
    die "COLAB_BIN not executable or not found: $COLAB_BIN"
fi

WORK_TMP="$(mktemp -d)"
TAR_PATH="${WORK_TMP}/cs2rl_src.tar.gz"
SETUP_PY="${WORK_TMP}/setup_vm.py"
PROBE_PY="${WORK_TMP}/probe_drive.py"
RUNNER_PY="${WORK_TMP}/remote_runner.py"

echo "[colab_run] Packaging repository tarball -> $TAR_PATH"
COPYFILE_DISABLE=1 tar -C "$REPO_ROOT" \
    --exclude=".git" \
    --exclude=".venv" \
    --exclude=".cache" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    --exclude=".pytest_cache" \
    --exclude=".ruff_cache" \
    --exclude=".mypy_cache" \
    --exclude="runs" \
    --exclude="outputs" \
    --exclude="artifacts" \
    --exclude="*.pt" \
    --exclude="*.tar" \
    --exclude="*.tar.gz" \
    --exclude=".DS_Store" \
    -czf "$TAR_PATH" .

echo "[colab_run] Starting Colab session '$SESSION' (gpu=$GPU, high_mem=$HIGH_MEM, playground=$HAS_PLAYGROUND)"
SESSION_CREATED=1
run_colab new "${NEW_ARGS[@]}"

echo "[colab_run] Uploading repo archive to /content/cs2rl_src.tar.gz"
run_colab upload -s "$SESSION" "$TAR_PATH" /content/cs2rl_src.tar.gz

echo "[colab_run] Installing Stage 3 Colab dependencies"
run_colab install -s "$SESSION" -r "$REPO_ROOT/scripts/requirements_colab.txt"
run_colab install -s "$SESSION" av duckdb editables einops hatchling huggingface-hub pyarrow timm pyyaml tqdm

cat > "$SETUP_PY" <<'PYEOF'
import os
import shutil
import site
import subprocess
import sys
import tarfile

subprocess.run(["python3", "--version"], check=False)
print(f"[setup_vm] sys.executable={sys.executable} version={sys.version.split()[0]}", flush=True)
subprocess.run(["df", "-h", "/content"], check=False)

src_dir = "/content/cs2rl"
if os.path.exists(src_dir):
    shutil.rmtree(src_dir)
os.makedirs(src_dir, exist_ok=True)
with tarfile.open("/content/cs2rl_src.tar.gz", "r:gz") as tf:
    tf.extractall(src_dir)

pip_cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation"]
if sys.version_info[:2] != (3, 12):
    pip_cmd.append("--ignore-requires-python")
pip_cmd.extend(["-e", src_dir])
res = subprocess.run(pip_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if res.stdout:
    print(res.stdout, flush=True)

if res.returncode != 0:
    print(f"[setup_vm] pip editable install exited {res.returncode}; trying uv fallback", flush=True)
    uv_bin = shutil.which("uv")
    uv_rc = 1
    if uv_bin:
        uv_res = subprocess.run(
            [uv_bin, "pip", "install", "--system", "--no-deps", "--no-build-isolation", "-e", src_dir],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if uv_res.stdout:
            print(uv_res.stdout, flush=True)
        uv_rc = uv_res.returncode
    if uv_rc != 0:
        sp_dirs = site.getsitepackages()
        if not sp_dirs:
            raise RuntimeError("No site-packages directory found for .pth fallback")
        pth_path = os.path.join(sp_dirs[0], "cs2rl_editable.pth")
        with open(pth_path, "w", encoding="utf-8") as fh:
            fh.write(os.path.join(src_dir, "src") + "\n")
        print(f"[setup_vm] Installed .pth fallback -> {pth_path}", flush=True)

subprocess.run(
    [sys.executable, "-c", "import cs2rl; print('[setup_vm] cs2rl=' + cs2rl.__file__)"],
    check=True,
)
os.makedirs("/content/cs2rl_work", exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)
import torch
print(f"[setup_vm] torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[setup_vm] device={torch.cuda.get_device_name(0)}")
try:
    import torchvision
    print(f"[setup_vm] torchvision={torchvision.__version__}")
except Exception as exc:
    print(f"[setup_vm] torchvision import warning: {exc}")
PYEOF

echo "[colab_run] Extracting repo & installing editable cs2rl on VM"
run_colab exec -s "$SESSION" --timeout 0 -f "$SETUP_PY"

CR_DRIVE_ROOT="$DRIVE_ROOT" python3 - "$PROBE_PY" <<'PYEOF'
import json
import os
import sys

drive_root_lit = json.dumps(os.environ["CR_DRIVE_ROOT"])
code = f"""import os
import pathlib

drive_root = {drive_root_lit}
mounted = os.path.ismount("/content/drive") or os.path.isdir("/content/drive/MyDrive")
if not mounted:
    print("DRIVE_STATUS=UNMOUNTED")
else:
    try:
        p = pathlib.Path(drive_root)
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".cs2rl_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        print("DRIVE_STATUS=MOUNTED")
    except Exception as exc:
        print(f"DRIVE_STATUS=ERROR:{{exc}}")
"""
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    fh.write(code)
PYEOF

probe_drive() {
    local out
    out="$(run_colab exec -s "$SESSION" -f "$PROBE_PY" 2>&1 || true)"
    if grep -q "DRIVE_STATUS=MOUNTED" <<<"$out"; then
        return 0
    fi
    return 1
}

ACTIVE_MIRROR_MODE=""
if [[ "$MIRROR_MODE" == "download" ]]; then
    ACTIVE_MIRROR_MODE="download"
else
    if probe_drive; then
        ACTIVE_MIRROR_MODE="drive"
    else
        if [[ "$MIRROR_MODE" == "drive" || "$REQUIRE_DRIVE" -eq 1 ]]; then
            echo "[colab_run] Drive not mounted. Run interactively: $COLAB_BIN drivemount -s $SESSION" >&2
            deadline=$(( $(date +%s) + DRIVE_WAIT_SEC ))
            mounted_ok=0
            while [[ $(date +%s) -lt $deadline ]]; do
                sleep 2
                if probe_drive; then
                    mounted_ok=1
                    break
                fi
            done
            if [[ "$mounted_ok" -ne 1 ]]; then
                die "Google Drive is not mounted or writable at '$DRIVE_ROOT' after waiting ${DRIVE_WAIT_SEC}s."
            fi
            ACTIVE_MIRROR_MODE="drive"
        else
            if [[ "$DRIVE_WAIT_SEC" -gt 0 ]]; then
                echo "[colab_run] Drive not mounted; polling up to ${DRIVE_WAIT_SEC}s before falling back to download." >&2
                deadline=$(( $(date +%s) + DRIVE_WAIT_SEC ))
                mounted_ok=0
                while [[ $(date +%s) -lt $deadline ]]; do
                    sleep 2
                    if probe_drive; then
                        mounted_ok=1
                        break
                    fi
                done
                if [[ "$mounted_ok" -eq 1 ]]; then
                    ACTIVE_MIRROR_MODE="drive"
                else
                    ACTIVE_MIRROR_MODE="download"
                fi
            else
                ACTIVE_MIRROR_MODE="download"
            fi
        fi
    fi
fi

if [[ "$ACTIVE_MIRROR_MODE" == "download" ]]; then
    mkdir -p "$LOCAL_MIRROR_DIR"
    touch "${LOCAL_MIRROR_DIR}/.write_test" && rm -f "${LOCAL_MIRROR_DIR}/.write_test" \
        || die "Local mirror directory is not writable: $LOCAL_MIRROR_DIR"
    echo "[colab_run] Active mirror mode: download -> $LOCAL_MIRROR_DIR"
else
    echo "[colab_run] Active mirror mode: drive -> $DRIVE_ROOT"
fi

UPLOAD_MIRROR_BUNDLE=0
LOCAL_BUNDLE_PATH="${LOCAL_MIRROR_DIR}/cs2rl_mirror_bundle.tar.gz"
if [[ "$ACTIVE_MIRROR_MODE" == "download" && ( "$MODE" == "train" || "$MODE" == "eval" ) ]]; then
    if [[ -n "$RESUME" || ( "$MODE" == "eval" && -z "$CHECKPOINT" ) ]]; then
        if [[ -f "$LOCAL_BUNDLE_PATH" ]]; then
            echo "[colab_run] Uploading local mirror bundle for resume/eval: $LOCAL_BUNDLE_PATH"
            run_colab upload -s "$SESSION" "$LOCAL_BUNDLE_PATH" /content/cs2rl_mirror_bundle_in.tar.gz
            UPLOAD_MIRROR_BUNDLE=1
        fi
    fi
fi

# Export configuration for embedded Python generator without fragile shell quoting
export CR_REPO_ROOT="/content/cs2rl"
export CR_WORK_ROOT="/content/cs2rl_work"
export CR_MODE="$MODE"
export CR_STAGE="$STAGE"
export CR_CONFIG="$CONFIG_PATH"
export CR_MIRROR_MODE="$ACTIVE_MIRROR_MODE"
export CR_DRIVE_ROOT="$DRIVE_ROOT"
export CR_REMOTE_DEVICE="$REMOTE_DEVICE"
export CR_MAX_RUNTIME_SEC="$MAX_RUNTIME_SEC"
export CR_IDLE_TIMEOUT_SEC="$IDLE_TIMEOUT_SEC"
export CR_UPLOAD_BUNDLE="$UPLOAD_MIRROR_BUNDLE"
export CR_RELEASE="$RELEASE"
export CR_MAPS="$MAPS"
export CR_PART="$PART"
export CR_MATCH_IDS="$MATCH_IDS"
export CR_MAX_WINDOWS="$MAX_WINDOWS"
export CR_WINDOW_FRAMES="$WINDOW_FRAMES"
export CR_EVAL_WINDOW_FRAMES="$EVAL_WINDOW_FRAMES"
export CR_MAX_STEPS="$MAX_STEPS"
export CR_EPOCHS="$EPOCHS"
export CR_BATCH_SIZE="$BATCH_SIZE"
export CR_NUM_VIEWS="$NUM_VIEWS"
export CR_SEED="$SEED"
export CR_DATA_DIR="$DATA_DIR"
export CR_VAL_DATA_DIR="$VAL_DATA_DIR"
export CR_EVAL_DATA_DIR="$EVAL_DATA_DIR"
export CR_CHECKPOINT="$CHECKPOINT"
export CR_OUT_JSON="$OUT_JSON"
export CR_RESUME="$RESUME"
export CR_ALLOW_UNSAFE_PICKLE="$ALLOW_UNSAFE_PICKLE"

python3 - "$RUNNER_PY" <<'GENPY'
import json
import os
import sys

out_path = sys.argv[1]
cfg_dict = {
    "repo_root": os.environ["CR_REPO_ROOT"],
    "work_root": os.environ["CR_WORK_ROOT"],
    "mode": os.environ["CR_MODE"],
    "stage": os.environ["CR_STAGE"],
    "config": os.environ["CR_CONFIG"],
    "mirror_mode": os.environ["CR_MIRROR_MODE"],
    "drive_root": os.environ["CR_DRIVE_ROOT"],
    "remote_device": os.environ["CR_REMOTE_DEVICE"],
    "max_runtime_sec": int(os.environ["CR_MAX_RUNTIME_SEC"]),
    "idle_timeout_sec": int(os.environ["CR_IDLE_TIMEOUT_SEC"]),
    "upload_bundle": os.environ["CR_UPLOAD_BUNDLE"] == "1",
    "release": os.environ["CR_RELEASE"],
    "maps": os.environ["CR_MAPS"],
    "part": os.environ["CR_PART"],
    "match_ids": os.environ["CR_MATCH_IDS"],
    "max_windows": os.environ["CR_MAX_WINDOWS"],
    "window_frames": os.environ["CR_WINDOW_FRAMES"],
    "eval_window_frames": int(os.environ["CR_EVAL_WINDOW_FRAMES"]),
    "max_steps": os.environ["CR_MAX_STEPS"],
    "epochs": os.environ["CR_EPOCHS"],
    "batch_size": os.environ["CR_BATCH_SIZE"],
    "num_views": os.environ["CR_NUM_VIEWS"],
    "seed": os.environ["CR_SEED"],
    "data_dir": os.environ["CR_DATA_DIR"],
    "val_data_dir": os.environ["CR_VAL_DATA_DIR"],
    "eval_data_dir": os.environ["CR_EVAL_DATA_DIR"],
    "checkpoint": os.environ["CR_CHECKPOINT"],
    "out_json": os.environ["CR_OUT_JSON"],
    "resume": os.environ["CR_RESUME"],
    "allow_unsafe_pickle": os.environ["CR_ALLOW_UNSAFE_PICKLE"] == "1",
}

template = r'''import json
import os
import pathlib
import queue
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

CFG = json.loads(__CFG_JSON_STR__)

REPO_ROOT = CFG["repo_root"]
WORK_ROOT = CFG["work_root"]
os.makedirs(WORK_ROOT, exist_ok=True)
os.chdir(REPO_ROOT)

JOB_START = time.monotonic()


def _split_list(raw):
    if not raw:
        return []
    return [tok for tok in raw.replace(",", " ").split() if tok]


def run_with_watchdog(cmd, *, poll_preempt_metrics=None, min_metrics_lines=3):
    max_runtime_sec = CFG["max_runtime_sec"]
    idle_timeout_sec = CFG["idle_timeout_sec"]
    print(f"[remote_runner] EXEC: {' '.join(cmd)}", flush=True)

    child_env = dict(os.environ)
    child_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    src_path = os.path.join(REPO_ROOT, "src")
    prev_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = f"{src_path}:{prev_pp}" if prev_pp else src_path

    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    last_output_ts = [time.monotonic()]
    timed_out_reason = [None]
    preempt_sent = [False]
    stop_evt = threading.Event()
    line_q = queue.Queue()

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            last_output_ts[0] = time.monotonic()
            line_q.put(line)
        line_q.put(None)

    def _kill_pg(sig):
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass

    def _watchdog():
        while not stop_evt.is_set():
            if proc.poll() is not None:
                break
            now = time.monotonic()
            if now - JOB_START > max_runtime_sec:
                timed_out_reason[0] = f"max_runtime_sec ({max_runtime_sec}s) exceeded"
            elif now - last_output_ts[0] > idle_timeout_sec:
                timed_out_reason[0] = f"idle_timeout_sec ({idle_timeout_sec}s) exceeded"

            if timed_out_reason[0] is not None:
                print(f"[watchdog] {timed_out_reason[0]}; sending SIGTERM", flush=True)
                _kill_pg(signal.SIGTERM)
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline and proc.poll() is None:
                    time.sleep(0.5)
                if proc.poll() is None:
                    print("[watchdog] Grace period elapsed; sending SIGKILL", flush=True)
                    _kill_pg(signal.SIGKILL)
                break

            if poll_preempt_metrics is not None and not preempt_sent[0]:
                mpath = pathlib.Path(poll_preempt_metrics)
                if mpath.exists():
                    lines = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if len(lines) >= min_metrics_lines:
                        preempt_sent[0] = True
                        print(
                            f"[remote_runner] Observed {len(lines)} lines in {mpath}; sending SIGTERM for preemption test",
                            flush=True,
                        )
                        try:
                            os.kill(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
            time.sleep(0.5)

    t_read = threading.Thread(target=_reader, daemon=True)
    t_watch = threading.Thread(target=_watchdog, daemon=True)
    t_read.start()
    t_watch.start()

    while True:
        item = line_q.get()
        if item is None:
            break
        sys.stdout.write(item)
        sys.stdout.flush()

    rc = proc.wait()
    stop_evt.set()
    t_watch.join(timeout=2.0)

    if timed_out_reason[0] is not None:
        raise SystemExit(124)
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


if CFG["upload_bundle"] and os.path.exists("/content/cs2rl_mirror_bundle_in.tar.gz"):
    print("[remote_runner] Extracting uploaded mirror bundle into /content/cs2rl_work", flush=True)
    with tarfile.open("/content/cs2rl_mirror_bundle_in.tar.gz", "r:gz") as tf:
        tf.extractall(WORK_ROOT)

mode = CFG["mode"]
stage = CFG["stage"]
config_path = CFG["config"]
device = CFG["remote_device"]
mirror_mode = CFG["mirror_mode"]
drive_root = CFG["drive_root"]

if mode == "smoke":
    import pandas as pd
    import torch

    smoke_train_dir = f"{WORK_ROOT}/data/smoke_train"
    smoke_eval_dir = f"{WORK_ROOT}/data/smoke_eval"
    smoke_run_dir = f"{WORK_ROOT}/runs/smoke_recon"
    cache_dir = f"{WORK_ROOT}/cache"
    eval_json = f"{smoke_run_dir}/eval_smoke.json"

    pack_a = [
        sys.executable,
        "scripts/pack_latents.py",
        "--config", config_path,
        "--release", "recon",
        "--split", "train",
        "--maps", "de_dust2",
        "--part", "1/3",
        "--multi-pov",
        "--max-views", "4",
        "--include-depth-masks",
        "--window-frames", "32",
        "--max-windows", "5",
        "--shard-size", "4",
        "--vae-backend", "diffusers",
        "--device", device,
        "--cache-dir", cache_dir,
        "--out-dir", smoke_train_dir,
    ]
    if mirror_mode == "drive":
        pack_a.extend(["--mirror-dir", f"{drive_root}/shards/smoke_train"])
    run_with_watchdog(pack_a)

    train_manifest = pd.read_parquet(f"{smoke_train_dir}/manifest.parquet")
    train_rounds = train_manifest[["match_id", "round_idx"]].drop_duplicates()
    if len(train_rounds) < 4:
        raise RuntimeError(f"Smoke train manifest has < 4 rounds: {len(train_rounds)}")

    pack_b = [
        sys.executable,
        "scripts/pack_latents.py",
        "--config", config_path,
        "--release", "recon",
        "--split", "test",
        "--maps", "de_dust2",
        "--multi-pov",
        "--max-views", "4",
        "--include-depth-masks",
        "--eval-window-frames", str(CFG["eval_window_frames"]),
        "--max-windows", "5",
        "--shard-size", "2",
        "--vae-backend", "diffusers",
        "--device", device,
        "--cache-dir", cache_dir,
        "--out-dir", smoke_eval_dir,
    ]
    if mirror_mode == "drive":
        pack_b.extend(["--mirror-dir", f"{drive_root}/shards/smoke_eval"])
    run_with_watchdog(pack_b)

    eval_manifest = pd.read_parquet(f"{smoke_eval_dir}/manifest.parquet")
    eval_rounds = eval_manifest[["match_id", "round_idx"]].drop_duplicates()
    if len(eval_rounds) < 4:
        raise RuntimeError(f"Smoke eval manifest has < 4 rounds: {len(eval_rounds)}")
    if not (eval_manifest["num_frames"] >= CFG["eval_window_frames"]).all():
        raise RuntimeError("Smoke eval manifest does not meet eval_window_frames requirement")

    train_base = [
        sys.executable,
        "scripts/train_world.py",
        "--config", config_path,
        "--stage", "smoke_recon",
        "--data-dir", smoke_train_dir,
        "--run-dir", smoke_run_dir,
        "--device", device,
        "--log-every", "1",
        "--allow-unsafe-pickle",
    ]
    if mirror_mode == "drive":
        train_base.extend(["--mirror-dir", f"{drive_root}/runs/smoke_recon"])
    if CFG["batch_size"]:
        train_base.extend(["--batch-size", CFG["batch_size"]])

    run_with_watchdog(
        train_base + ["--max-steps", "500"],
        poll_preempt_metrics=f"{smoke_run_dir}/metrics.jsonl",
        min_metrics_lines=3,
    )

    latest_ckpt = f"{smoke_run_dir}/latest.pt"
    if not os.path.exists(latest_ckpt):
        raise RuntimeError("latest.pt missing after SIGTERM preemption")
    payload = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    preempt_step = int(payload["global_step"])
    if preempt_step < 3:
        raise RuntimeError(f"Expected preempt_step >= 3, got {preempt_step}")
    if mirror_mode == "drive":
        drive_latest = f"{drive_root}/runs/smoke_recon/latest.pt"
        if not os.path.exists(drive_latest):
            raise RuntimeError(f"Drive mirror latest.pt missing: {drive_latest}")

    target_steps = max(40, preempt_step + 5)
    run_with_watchdog(
        train_base + ["--resume", "auto", "--max-steps", str(target_steps)]
    )

    payload2 = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    if int(payload2["global_step"]) != target_steps:
        raise RuntimeError(f"Expected resumed global_step={target_steps}, got {payload2['global_step']}")

    eval_cmd = [
        sys.executable,
        "-m", "cs2rl.eval.offline_world",
        "--config", config_path,
        "--stage", "smoke_recon",
        "--checkpoint", latest_ckpt,
        "--data-dir", smoke_eval_dir,
        "--device", device,
        "--vae-backend", "diffusers",
        "--out-json", eval_json,
        "--dry-run",
        "--allow-unsafe-pickle",
    ]
    run_with_watchdog(eval_cmd)

    with open(eval_json, encoding="utf-8") as fh:
        eval_payload = json.load(fh)
    print(f"[remote_runner] Eval JSON keys: {sorted(eval_payload.keys())}", flush=True)

    if mirror_mode == "drive":
        drive_run = f"{drive_root}/runs/smoke_recon"
        os.makedirs(drive_run, exist_ok=True)
        shutil.copy2(eval_json, f"{drive_run}/eval_smoke.json")
        for req in [
            f"{drive_run}/latest.pt",
            f"{drive_run}/eval_smoke.json",
            f"{drive_root}/shards/smoke_train/manifest.parquet",
        ]:
            if not os.path.exists(req) or os.path.getsize(req) == 0:
                raise RuntimeError(f"Missing Drive mirror artifact: {req}")

elif mode == "pack":
    out_dir = CFG["data_dir"] or f"{WORK_ROOT}/data/{stage}"
    cmd = [
        sys.executable,
        "scripts/pack_latents.py",
        "--config", config_path,
        "--device", device,
        "--vae-backend", "diffusers",
        "--cache-dir", f"{WORK_ROOT}/cache",
        "--out-dir", out_dir,
        "--multi-pov",
    ]
    if CFG["release"]:
        cmd.extend(["--release", CFG["release"]])
    maps = _split_list(CFG["maps"])
    if maps:
        cmd.append("--maps")
        cmd.extend(maps)
    if CFG["part"]:
        cmd.extend(["--part", CFG["part"]])
    match_ids = _split_list(CFG["match_ids"])
    if match_ids:
        cmd.append("--match-ids")
        cmd.extend(match_ids)
    if CFG["max_windows"]:
        cmd.extend(["--max-windows", CFG["max_windows"]])
    if CFG["window_frames"]:
        cmd.extend(["--window-frames", CFG["window_frames"]])
    if CFG["num_views"]:
        cmd.extend(["--max-views", CFG["num_views"]])
    if mirror_mode == "drive":
        cmd.extend(["--mirror-dir", f"{drive_root}/shards/{stage}"])
    run_with_watchdog(cmd)

elif mode == "train":
    data_dir = CFG["data_dir"] or f"{WORK_ROOT}/data/{stage}"
    run_dir = f"{WORK_ROOT}/runs/{stage}"
    cmd = [
        sys.executable,
        "scripts/train_world.py",
        "--config", config_path,
        "--stage", stage,
        "--data-dir", data_dir,
        "--run-dir", run_dir,
        "--device", device,
        "--log-every", "10",
    ]
    if CFG["val_data_dir"]:
        cmd.extend(["--val-data-dir", CFG["val_data_dir"]])
    if mirror_mode == "drive":
        cmd.extend(["--mirror-dir", f"{drive_root}/runs/{stage}"])
    if CFG["max_steps"]:
        cmd.extend(["--max-steps", CFG["max_steps"]])
    if CFG["epochs"]:
        cmd.extend(["--epochs", CFG["epochs"]])
    if CFG["batch_size"]:
        cmd.extend(["--batch-size", CFG["batch_size"]])
    if CFG["num_views"]:
        cmd.extend(["--num-views", CFG["num_views"]])
    if CFG["seed"]:
        cmd.extend(["--seed", CFG["seed"]])
    if CFG["resume"]:
        cmd.extend(["--resume", CFG["resume"]])
    if CFG["allow_unsafe_pickle"]:
        cmd.append("--allow-unsafe-pickle")
    run_with_watchdog(cmd)

elif mode == "eval":
    ckpt = CFG["checkpoint"] or f"{WORK_ROOT}/runs/{stage}/latest.pt"
    eval_dir = CFG["eval_data_dir"] or CFG["data_dir"] or f"{WORK_ROOT}/data/{stage}_eval"
    out_json = CFG["out_json"] or f"{WORK_ROOT}/runs/{stage}/eval.json"
    out_parent = os.path.dirname(out_json)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    cmd = [
        sys.executable,
        "-m", "cs2rl.eval.offline_world",
        "--config", config_path,
        "--stage", stage,
        "--checkpoint", ckpt,
        "--data-dir", eval_dir,
        "--device", device,
        "--vae-backend", "diffusers",
        "--out-json", out_json,
    ]
    if CFG["allow_unsafe_pickle"]:
        cmd.append("--allow-unsafe-pickle")
    run_with_watchdog(cmd)
    if mirror_mode == "drive":
        drive_run = f"{drive_root}/runs/{stage}"
        os.makedirs(drive_run, exist_ok=True)
        shutil.copy2(out_json, f"{drive_run}/{os.path.basename(out_json)}")
    elif mirror_mode == "download":
        stage_run_dir = pathlib.Path(f"{WORK_ROOT}/runs/{stage}")
        stage_run_dir.mkdir(parents=True, exist_ok=True)
        mirror_eval_dst = stage_run_dir / os.path.basename(out_json)
        if os.path.abspath(out_json) != os.path.abspath(mirror_eval_dst):
            shutil.copy2(out_json, mirror_eval_dst)

if mirror_mode == "download":
    bundle_path = "/content/cs2rl_mirror_bundle.tar.gz"
    print(f"[remote_runner] Creating download mirror bundle -> {bundle_path}", flush=True)
    with tarfile.open(bundle_path, "w:gz") as tf:
        work_p = pathlib.Path(WORK_ROOT)
        runs_p = work_p / "runs"
        if runs_p.exists():
            tf.add(runs_p, arcname="runs")
        data_p = work_p / "data"
        if data_p.exists():
            for mf in data_p.rglob("manifest.*"):
                tf.add(mf, arcname=str(mf.relative_to(work_p)))
    if not os.path.exists(bundle_path) or os.path.getsize(bundle_path) == 0:
        raise RuntimeError("Failed to create non-empty mirror bundle")
'''

with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(template.replace("__CFG_JSON_STR__", json.dumps(json.dumps(cfg_dict))))
GENPY

echo "[colab_run] Running remote Colab workload (mode=$MODE, stage=$STAGE)"
run_colab exec -s "$SESSION" --timeout 0 -f "$RUNNER_PY"

if [[ "$ACTIVE_MIRROR_MODE" == "download" ]]; then
    echo "[colab_run] Downloading mirror bundle -> $LOCAL_BUNDLE_PATH"
    run_colab download -s "$SESSION" /content/cs2rl_mirror_bundle.tar.gz "$LOCAL_BUNDLE_PATH"
    [[ -s "$LOCAL_BUNDLE_PATH" ]] || die "Downloaded mirror bundle is missing or empty: $LOCAL_BUNDLE_PATH"
    tar -xzf "$LOCAL_BUNDLE_PATH" -C "$LOCAL_MIRROR_DIR"

    if [[ "$MODE" == "smoke" ]]; then
        [[ -s "${LOCAL_MIRROR_DIR}/runs/smoke_recon/latest.pt" ]] || die "Mirror missing runs/smoke_recon/latest.pt"
        [[ -s "${LOCAL_MIRROR_DIR}/runs/smoke_recon/eval_smoke.json" ]] || die "Mirror missing runs/smoke_recon/eval_smoke.json"
    elif [[ "$MODE" == "train" ]]; then
        [[ -s "${LOCAL_MIRROR_DIR}/runs/${STAGE}/latest.pt" ]] || die "Mirror missing runs/${STAGE}/latest.pt"
    elif [[ "$MODE" == "eval" ]]; then
        eval_base="eval.json"
        if [[ -n "$OUT_JSON" ]]; then
            eval_base="$(basename "$OUT_JSON")"
        fi
        [[ -s "${LOCAL_MIRROR_DIR}/runs/${STAGE}/${eval_base}" ]] || die "Mirror missing runs/${STAGE}/${eval_base}"
    fi
    echo "[colab_run] Mirror bundle verified in $LOCAL_MIRROR_DIR"
fi

echo "[colab_run] Completed mode=$MODE stage=$STAGE session=$SESSION"
