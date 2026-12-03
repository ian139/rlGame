#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

COLAB_BIN="${COLAB_BIN:-/Users/ian/.local/bin/colab}"
COLAB_CONFIG="${COLAB_CONFIG:-}"
COLAB_AUTH="${COLAB_AUTH:-}"

GPU="A100"
GPU_FALLBACKS=""
GPU_FALLBACKS_SET=0
NO_GPU_FALLBACK=0
HIGH_MEM=0
MODE="smoke"
VARIANT=""
SESSION=""
CONFIG_PATH=""
DRIVE_ROOT="/content/drive/MyDrive/cs2rl/stage2"
MIRROR_MODE="auto"
REQUIRE_DRIVE=0
DRIVE_WAIT_SEC=""
LOCAL_MIRROR_DIR=""
MAX_RUNTIME_SEC=""
IDLE_TIMEOUT_SEC=""
KEEP_SESSION=0
DRY_RUN=0

RELEASE=""
SPLIT=""
MAPS=""
MATCH_IDS=""
MAX_MATCHES=""
MAX_WINDOWS=""
WINDOW_FRAMES=""
SAMPLES_PER_SHARD=""
SCENARIO=""
MULTI_POV=0
MAX_VIEWS=""
BACKBONE=""
CRITIC_CKPT="runs/stage1/best_critic.pt"
ADV_SIDECAR=""
INIT_CHECKPOINT=""
SHARDS_DIR=""
VAL_SHARDS_DIR=""
RUN_NAME=""
CHECKPOINT=""
OUT_DIR=""
OUT_PREFIX=""
RESUME=""
MAX_STEPS=""
EPOCHS=""
BATCH_SIZE=""
GRAD_ACCUM_STEPS=""
NUM_WORKERS=""
EVAL_EVERY_STEPS=""
SAVE_EVERY_SECONDS=""
SEED=""
MAX_ROUNDS=""
VISUALIZE=0
NUM_VIZ_ROUNDS=""
VIDEO_MAX_FRAMES=""
ALLOW_TEST_EVAL=0
CACHE_DIR=""
TRAJ_CACHE_DIR=""

SESSION_ATTEMPTED=0
SESSION_CREATED=0
WORK_TMP=""
ACTIVE_CHILD_PID=""

usage() {
    cat <<'EOF'
Usage: scripts/colab_run_stage2.sh [OPTIONS]

Wraps google-colab-cli (`COLAB_BIN`, default /Users/ian/.local/bin/colab) to run
Stage 2 cs2rl H.264/NPZ shard packing, critic advantage precomputation, policy
training, 4-slice evaluation + overlay visualization, and recon Dust II smoke tests.

Session & Hardware Options:
  --gpu <T4|L4|G4|H100|A100|CPU>  Primary Colab accelerator tier (default: A100)
  --gpu-fallbacks <csv>           Fallback GPU tiers if `colab new` fails
                                  (default: L4,T4 when --gpu A100; empty otherwise)
  --no-gpu-fallback               Disable automatic GPU fallback on `colab new` failure
  --high-mem                      Pass --high-mem to `colab new` (omitted on L4 and CPU)
  --session <name>                Colab session name (default: cs2rl-stage2-<mode>-<UTC_TS>)
  --keep-session                  Do not run `colab stop` on exit
  --dry-run                       Validate args, print full execution plan, exit 0

Workflow & Mirroring Options:
  --mode <smoke|pack|precompute|train|eval>
                                  Execution mode (default: smoke)
  --variant <a|b1|b2|c>           Stage 2 policy ablation variant
                                  (default: c for smoke/action_awr.yaml, b2 for action_bc.yaml)
  --config <path>                 Config YAML path relative to repo root
                                  (default: configs/action_awr.yaml for variant c/precompute,
                                   configs/action_bc.yaml otherwise)
  --drive-root <path>             Google Drive mirror root on VM
                                  (default: /content/drive/MyDrive/cs2rl/stage2)
  --mirror-mode <auto|drive|download>
                                  Artifact mirror strategy (default: auto)
  --require-drive                 Require mounted Google Drive; reject --mirror-mode download
  --drive-wait-sec <int>          Seconds to poll for `colab drivemount` (default: 0 auto, 180 drive)
  --local-mirror-dir <path>       Host directory for `colab download` mirror & resume upload
                                  (default: runs/stage2_smoke/<session> for smoke,
                                   runs/colab_mirror/<session> otherwise)
  --max-runtime-sec <int>         In-VM wall-clock watchdog limit
                                  (default: 3600 smoke [max 3600], 14400 others)
  --idle-timeout-sec <int>        In-VM output-stall watchdog limit (default: 900 smoke, 600 others)

Stage 2 Overrides:
  --release <recon|1k|10k|25k>    HF dataset release override
  --split <train|val|test>        Dataset split override
  --maps <list>                   Comma- or space-separated map names (e.g. de_dust2)
  --match-ids <list>              Comma- or space-separated match IDs
  --max-matches <int>             Max matches override
  --max-windows <int>             Max windows override for pack_shards.py
  --window-frames <int>           Window length in 32 Hz frames override
  --samples-per-shard <int>       Windows per compact shard override
  --scenario <name>               Scenario mining mode override (e.g. balanced)
  --multi-pov                     Enable --multi-pov during shard packing
  --max-views <int>               Max POV views per window
  --backbone <dinov2_s|vit_s>     Policy visual backbone override
  --critic-ckpt <path>            Stage 1 critic checkpoint (default: runs/stage1/best_critic.pt)
  --adv-sidecar <path>            Remote/local path for advantage Parquet sidecar
  --init-checkpoint <path|none>   Optional warm-start checkpoint for training
  --shards-dir <path>             Remote training/pack shards directory override
  --val-shards-dir <path>         Remote validation shards directory override
  --run-name <name>               Run subdirectory name under work_root/runs (default: stage2_<variant>)
  --checkpoint <path>             Remote policy checkpoint path for eval
  --out-dir <path>                Remote eval output directory override
  --out-prefix <name>             Remote eval report filename prefix
  --resume <auto|none|path>       Resume spec for training
  --max-steps <int>               Max optimizer steps override
  --epochs <int>                  Training epochs override
  --batch-size <int>              Training batch size override
  --grad-accum-steps <int>        Gradient accumulation steps override
  --num-workers <int>             DataLoader workers override
  --eval-every-steps <int>        Validation/checkpoint cadence override
  --save-every-seconds <float>    Time-based checkpoint cadence override
  --seed <int>                    Random seed override
  --max-rounds <int>              Max eval rounds override
  --visualize                     Export side-by-side overlay MP4s in eval mode
  --num-viz-rounds <int>          Number of eval rounds to render as MP4
  --video-max-frames <int>        Max frames per exported overlay MP4
  --allow-test-eval               Pass --allow-test-eval to eval_policy.py
  --cache-dir <path>              Remote HF cache dir override
  --traj-cache-dir <path>         Remote Stage 1 trajectory cache dir override
  -h, --help                      Show this help message and exit
EOF
}

die() {
    echo "[colab_run_stage2] ERROR: $*" >&2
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

run_colab_exec() {
    local exec_args=(exec -s "$SESSION" --timeout 0)
    if [[ -n "${HF_TOKEN:-}" ]]; then
        exec_args+=(--env "HF_TOKEN=${HF_TOKEN}")
    fi
    exec_args+=("$@")
    run_colab "${exec_args[@]}"
}

upload_file_to_vm() {
    local local_path="$1"
    local remote_path="$2"
    local chunk_bytes=$((12 * 1024 * 1024))
    local file_size
    file_size="$(wc -c < "$local_path" | tr -d ' ')"
    if [[ "$file_size" -le "$chunk_bytes" ]]; then
        run_colab upload -s "$SESSION" "$local_path" "$remote_path"
        return 0
    fi

    local chunk_dir="${WORK_TMP}/upload_chunks"
    rm -rf "$chunk_dir"
    mkdir -p "$chunk_dir"
    python3 - "$local_path" "$chunk_dir" "$chunk_bytes" <<'SPLITPY'
import pathlib
import sys

src = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
chunk_size = int(sys.argv[3])
idx = 0
with src.open("rb") as fh:
    while True:
        buf = fh.read(chunk_size)
        if not buf:
            break
        (out_dir / f"part_{idx:04d}").write_bytes(buf)
        idx += 1
print(f"[colab_run_stage2] Split {src.name} ({src.stat().st_size} bytes) into {idx} chunks")
SPLITPY

    local remote_chunks=()
    local part
    for part in "$chunk_dir"/part_*; do
        local pname
        pname="$(basename "$part")"
        local rpart="/content/.cs2rl_up_${pname}"
        run_colab upload -s "$SESSION" "$part" "$rpart"
        remote_chunks+=("$rpart")
    done

    local assemble_py="${WORK_TMP}/assemble_upload.py"
    python3 - "$assemble_py" "$remote_path" "$file_size" ${remote_chunks[@]+"${remote_chunks[@]}"} <<'ASMPY'
import json
import sys

out_py = sys.argv[1]
remote_dst = sys.argv[2]
expected_bytes = int(sys.argv[3])
chunks = sys.argv[4:]
code = f"""import os
import pathlib

dst = pathlib.Path({json.dumps(remote_dst)})
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.with_suffix(dst.suffix + ".part")
chunks = {json.dumps(chunks)}
written = 0
with tmp.open("wb") as out_fh:
    for c in chunks:
        p = pathlib.Path(c)
        data = p.read_bytes()
        out_fh.write(data)
        written += len(data)
        p.unlink(missing_ok=True)
if written != {expected_bytes}:
    raise RuntimeError(f"Reassembled byte count mismatch: {{written}} != {expected_bytes}")
os.replace(tmp, dst)
print(f"[colab_run_stage2] Reassembled {{dst}} ({{written}} bytes)")
"""
with open(out_py, "w", encoding="utf-8") as fh:
    fh.write(code)
ASMPY
    run_colab_exec -f "$assemble_py"
    rm -rf "$chunk_dir"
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
    if [[ -n "${ACTIVE_CHILD_PID:-}" ]]; then
        kill -TERM "$ACTIVE_CHILD_PID" 2>/dev/null || true
        wait "$ACTIVE_CHILD_PID" 2>/dev/null || true
        ACTIVE_CHILD_PID=""
    fi
    if [[ "$DRY_RUN" -eq 0 && ( "$SESSION_CREATED" -eq 1 || "$SESSION_ATTEMPTED" -eq 1 ) ]]; then
        if [[ "$KEEP_SESSION" -eq 0 ]]; then
            echo "[colab_run_stage2] Stopping Colab session: $SESSION" >&2
            run_colab_sync stop -s "$SESSION" >/dev/null 2>&1 || true
            local sessions_out=""
            sessions_out="$(run_colab_sync sessions 2>&1 || true)"
            if grep -Fq "$SESSION" <<<"$sessions_out"; then
                sleep 2
                run_colab_sync stop -s "$SESSION" >/dev/null 2>&1 || true
                sessions_out="$(run_colab_sync sessions 2>&1 || true)"
            fi
            echo "[colab_run_stage2] Colab sessions after stop:" >&2
            printf '%s\n' "$sessions_out" >&2
            echo "[colab_run_stage2] Colab usage (after):" >&2
            run_colab_sync usage >&2 || true
        else
            echo "[colab_run_stage2] --keep-session set; leaving session $SESSION active" >&2
            echo "[colab_run_stage2] Colab usage (after):" >&2
            run_colab_sync usage >&2 || true
        fi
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
        --gpu-fallbacks)
            [[ $# -ge 2 ]] || die "--gpu-fallbacks requires an argument"
            GPU_FALLBACKS="$2"; GPU_FALLBACKS_SET=1; shift 2 ;;
        --no-gpu-fallback)
            NO_GPU_FALLBACK=1; shift ;;
        --high-mem)
            HIGH_MEM=1; shift ;;
        --session)
            [[ $# -ge 2 ]] || die "--session requires an argument"
            SESSION="$2"; shift 2 ;;
        --mode)
            [[ $# -ge 2 ]] || die "--mode requires an argument"
            MODE="$2"; shift 2 ;;
        --variant)
            [[ $# -ge 2 ]] || die "--variant requires an argument"
            VARIANT="$2"; shift 2 ;;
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
        --split)
            [[ $# -ge 2 ]] || die "--split requires an argument"
            SPLIT="$2"; shift 2 ;;
        --maps)
            [[ $# -ge 2 ]] || die "--maps requires an argument"
            MAPS="$2"; shift 2 ;;
        --match-ids)
            [[ $# -ge 2 ]] || die "--match-ids requires an argument"
            MATCH_IDS="$2"; shift 2 ;;
        --max-matches)
            [[ $# -ge 2 ]] || die "--max-matches requires an argument"
            MAX_MATCHES="$2"; shift 2 ;;
        --max-windows)
            [[ $# -ge 2 ]] || die "--max-windows requires an argument"
            MAX_WINDOWS="$2"; shift 2 ;;
        --window-frames)
            [[ $# -ge 2 ]] || die "--window-frames requires an argument"
            WINDOW_FRAMES="$2"; shift 2 ;;
        --samples-per-shard|--shard-size)
            [[ $# -ge 2 ]] || die "$1 requires an argument"
            SAMPLES_PER_SHARD="$2"; shift 2 ;;
        --scenario)
            [[ $# -ge 2 ]] || die "--scenario requires an argument"
            SCENARIO="$2"; shift 2 ;;
        --multi-pov)
            MULTI_POV=1; shift ;;
        --max-views)
            [[ $# -ge 2 ]] || die "--max-views requires an argument"
            MAX_VIEWS="$2"; shift 2 ;;
        --backbone)
            [[ $# -ge 2 ]] || die "--backbone requires an argument"
            BACKBONE="$2"; shift 2 ;;
        --critic-ckpt)
            [[ $# -ge 2 ]] || die "--critic-ckpt requires an argument"
            CRITIC_CKPT="$2"; shift 2 ;;
        --adv-sidecar)
            [[ $# -ge 2 ]] || die "--adv-sidecar requires an argument"
            ADV_SIDECAR="$2"; shift 2 ;;
        --init-checkpoint)
            [[ $# -ge 2 ]] || die "--init-checkpoint requires an argument"
            INIT_CHECKPOINT="$2"; shift 2 ;;
        --shards-dir)
            [[ $# -ge 2 ]] || die "--shards-dir requires an argument"
            SHARDS_DIR="$2"; shift 2 ;;
        --val-shards-dir)
            [[ $# -ge 2 ]] || die "--val-shards-dir requires an argument"
            VAL_SHARDS_DIR="$2"; shift 2 ;;
        --run-name)
            [[ $# -ge 2 ]] || die "--run-name requires an argument"
            RUN_NAME="$2"; shift 2 ;;
        --checkpoint)
            [[ $# -ge 2 ]] || die "--checkpoint requires an argument"
            CHECKPOINT="$2"; shift 2 ;;
        --out-dir)
            [[ $# -ge 2 ]] || die "--out-dir requires an argument"
            OUT_DIR="$2"; shift 2 ;;
        --out-prefix)
            [[ $# -ge 2 ]] || die "--out-prefix requires an argument"
            OUT_PREFIX="$2"; shift 2 ;;
        --resume)
            [[ $# -ge 2 ]] || die "--resume requires an argument"
            RESUME="$2"; shift 2 ;;
        --max-steps)
            [[ $# -ge 2 ]] || die "--max-steps requires an argument"
            MAX_STEPS="$2"; shift 2 ;;
        --epochs)
            [[ $# -ge 2 ]] || die "--epochs requires an argument"
            EPOCHS="$2"; shift 2 ;;
        --batch-size)
            [[ $# -ge 2 ]] || die "--batch-size requires an argument"
            BATCH_SIZE="$2"; shift 2 ;;
        --grad-accum-steps)
            [[ $# -ge 2 ]] || die "--grad-accum-steps requires an argument"
            GRAD_ACCUM_STEPS="$2"; shift 2 ;;
        --num-workers)
            [[ $# -ge 2 ]] || die "--num-workers requires an argument"
            NUM_WORKERS="$2"; shift 2 ;;
        --eval-every-steps)
            [[ $# -ge 2 ]] || die "--eval-every-steps requires an argument"
            EVAL_EVERY_STEPS="$2"; shift 2 ;;
        --save-every-seconds)
            [[ $# -ge 2 ]] || die "--save-every-seconds requires an argument"
            SAVE_EVERY_SECONDS="$2"; shift 2 ;;
        --seed)
            [[ $# -ge 2 ]] || die "--seed requires an argument"
            SEED="$2"; shift 2 ;;
        --max-rounds)
            [[ $# -ge 2 ]] || die "--max-rounds requires an argument"
            MAX_ROUNDS="$2"; shift 2 ;;
        --visualize)
            VISUALIZE=1; shift ;;
        --num-viz-rounds)
            [[ $# -ge 2 ]] || die "--num-viz-rounds requires an argument"
            NUM_VIZ_ROUNDS="$2"; shift 2 ;;
        --video-max-frames)
            [[ $# -ge 2 ]] || die "--video-max-frames requires an argument"
            VIDEO_MAX_FRAMES="$2"; shift 2 ;;
        --allow-test-eval)
            ALLOW_TEST_EVAL=1; shift ;;
        --cache-dir)
            [[ $# -ge 2 ]] || die "--cache-dir requires an argument"
            CACHE_DIR="$2"; shift 2 ;;
        --traj-cache-dir)
            [[ $# -ge 2 ]] || die "--traj-cache-dir requires an argument"
            TRAJ_CACHE_DIR="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown option: $1 (see --help)" ;;
    esac
done

validate_gpu() {
    case "$1" in
        T4|L4|G4|H100|A100|CPU) ;;
        *) die "Invalid GPU tier '$1'. Allowed: T4, L4, G4, H100, A100, CPU" ;;
    esac
}

validate_gpu "$GPU"

case "$MODE" in
    smoke|pack|precompute|train|eval) ;;
    *) die "Invalid --mode '$MODE'. Allowed: smoke, pack, precompute, train, eval" ;;
esac

if [[ -n "$VARIANT" ]]; then
    case "$VARIANT" in
        a|b1|b2|c) ;;
        *) die "Invalid --variant '$VARIANT'. Allowed: a, b1, b2, c" ;;
    esac
else
    if [[ "$MODE" == "smoke" || "$MODE" == "precompute" ]]; then
        VARIANT="c"
    elif [[ "$CONFIG_PATH" == *"action_awr.yaml" ]]; then
        VARIANT="c"
    else
        VARIANT="b2"
    fi
fi

if [[ -z "$CONFIG_PATH" ]]; then
    if [[ "$VARIANT" == "c" || "$MODE" == "precompute" ]]; then
        CONFIG_PATH="configs/action_awr.yaml"
    else
        CONFIG_PATH="configs/action_bc.yaml"
    fi
fi

if [[ -n "$BACKBONE" ]]; then
    case "$BACKBONE" in
        dinov2_s|vit_s|vit_small_patch14_dinov2|vit_small_patch16_224) ;;
        *) die "Invalid --backbone '$BACKBONE'. Allowed: dinov2_s, vit_s" ;;
    esac
fi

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

if ! [[ "$MAX_RUNTIME_SEC" =~ ^[0-9]+$ ]] || [[ "$MAX_RUNTIME_SEC" -le 0 ]]; then
    die "--max-runtime-sec must be a positive integer, got '$MAX_RUNTIME_SEC'"
fi
if [[ "$MODE" == "smoke" && "$MAX_RUNTIME_SEC" -gt 3600 ]]; then
    die "Smoke mode --max-runtime-sec cannot exceed 3600 seconds (60 minutes), got '$MAX_RUNTIME_SEC'"
fi

if [[ -z "$IDLE_TIMEOUT_SEC" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        IDLE_TIMEOUT_SEC=900
    else
        IDLE_TIMEOUT_SEC=600
    fi
fi

if ! [[ "$IDLE_TIMEOUT_SEC" =~ ^[0-9]+$ ]] || [[ "$IDLE_TIMEOUT_SEC" -le 0 ]]; then
    die "--idle-timeout-sec must be a positive integer, got '$IDLE_TIMEOUT_SEC'"
fi

if [[ "$MODE" == "precompute" && -n "$MAPS" ]]; then
    _pre_maps_norm="${MAPS//,/ }"
    read -r -a _pre_maps_arr <<<"$_pre_maps_norm"
    if [[ "${#_pre_maps_arr[@]}" -gt 1 ]]; then
        die "--mode precompute only supports a single map via scripts/train_policy.py --map, got --maps '$MAPS'"
    fi
fi

if [[ -z "$SESSION" ]]; then
    SESSION="cs2rl-stage2-${MODE}-$(date -u +%Y%m%d_%H%M%S)"
fi

if [[ -z "$LOCAL_MIRROR_DIR" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        LOCAL_MIRROR_DIR="${REPO_ROOT}/runs/stage2_smoke/${SESSION}"
    else
        LOCAL_MIRROR_DIR="${REPO_ROOT}/runs/colab_mirror/${SESSION}"
    fi
fi

if [[ -z "$RUN_NAME" ]]; then
    if [[ "$MODE" == "smoke" ]]; then
        RUN_NAME="smoke_recon"
    else
        RUN_NAME="stage2_${VARIANT}"
    fi
fi

# Build ordered GPU candidate list with automatic fallback (default A100 -> L4 -> T4).
GPU_CANDIDATES=("$GPU")
if [[ "$NO_GPU_FALLBACK" -eq 0 && "$GPU" != "CPU" ]]; then
    if [[ "$GPU_FALLBACKS_SET" -eq 1 ]]; then
        IFS=',' read -r -a _raw_fb <<<"${GPU_FALLBACKS// /,}"
    elif [[ "$GPU" == "A100" ]]; then
        _raw_fb=("L4" "T4")
    else
        _raw_fb=()
    fi
    for _fb in ${_raw_fb[@]+"${_raw_fb[@]}"}; do
        [[ -n "$_fb" ]] || continue
        validate_gpu "$_fb"
        already=0
        for _existing in "${GPU_CANDIDATES[@]}"; do
            if [[ "$_existing" == "$_fb" ]]; then
                already=1
                break
            fi
        done
        if [[ "$already" -eq 0 ]]; then
            GPU_CANDIDATES+=("$_fb")
        fi
    done
fi

REMOTE_DEVICE="cuda"
if [[ "$GPU" == "CPU" ]]; then
    REMOTE_DEVICE="cpu"
fi

HF_TOKEN_SET="false"
if [[ -n "${HF_TOKEN:-}" ]]; then
    HF_TOKEN_SET="true"
fi

NEEDS_CRITIC=0
if [[ "$MODE" == "smoke" || "$MODE" == "precompute" || ( "$MODE" == "train" && "$VARIANT" == "c" && -z "$ADV_SIDECAR" ) ]]; then
    NEEDS_CRITIC=1
fi
if [[ "$MODE" == "train" && "$VARIANT" == "c" ]]; then
    # Even if adv_sidecar is pre-existing on remote, keep CRITIC_CKPT check consistent if local exists or explicit.
    if [[ -n "$ADV_SIDECAR" && "$CRITIC_CKPT" == "runs/stage1/best_critic.pt" && ! -f "${REPO_ROOT}/${CRITIC_CKPT}" ]]; then
        NEEDS_CRITIC=0
    fi
fi

REMOTE_CRITIC_CKPT="$CRITIC_CKPT"
UPLOAD_CRITIC=0
if [[ "$NEEDS_CRITIC" -eq 1 && "$CRITIC_CKPT" != /content/* ]]; then
    UPLOAD_CRITIC=1
    REMOTE_CRITIC_CKPT="/content/cs2rl_work/stage1/$(basename "$CRITIC_CKPT")"
fi

HAS_PLAYGROUND=0
if command -v colab-playground >/dev/null 2>&1; then
    HAS_PLAYGROUND=1
fi

build_new_args_desc() {
    local gpu_tier="$1"
    local args="-s $SESSION"
    if [[ "$gpu_tier" != "CPU" ]]; then
        args+=" --gpu $gpu_tier"
        if [[ "$HIGH_MEM" -eq 1 && "$gpu_tier" != "L4" ]]; then
            args+=" --high-mem"
        fi
    fi
    printf '%s' "$args"
}

if [[ "$DRY_RUN" -eq 1 ]]; then
    ENV_NOTE=""
    if [[ "$HF_TOKEN_SET" == "true" ]]; then
        ENV_NOTE=" --env HF_TOKEN=<redacted>"
    fi
    cat <<EOF
[colab_run_stage2] DRY RUN PLAN
  repo_root:        $REPO_ROOT
  colab_bin:        $COLAB_BIN
  colab_playground: $HAS_PLAYGROUND
  session:          $SESSION
  gpu_candidates:   ${GPU_CANDIDATES[*]} (primary remote device: $REMOTE_DEVICE, high_mem=$HIGH_MEM, omit --high-mem on L4/CPU)
  mode:             $MODE
  variant:          $VARIANT
  config:           $CONFIG_PATH
  run_name:         $RUN_NAME
  hf_token_set:     $HF_TOKEN_SET
  critic_ckpt:      $CRITIC_CKPT (upload=$UPLOAD_CRITIC -> $REMOTE_CRITIC_CKPT)
  mirror_mode:      $MIRROR_MODE (require_drive=$REQUIRE_DRIVE, wait=${DRIVE_WAIT_SEC}s)
  drive_root:       $DRIVE_ROOT (subdirs: ${DRIVE_ROOT}/shards, ${DRIVE_ROOT}/runs)
  local_mirror_dir: $LOCAL_MIRROR_DIR
  watchdog:         max_runtime_sec=$MAX_RUNTIME_SEC idle_timeout_sec=$IDLE_TIMEOUT_SEC
  keep_session:     $KEEP_SESSION

Host CLI sequence:
  0. Host preflight (HF recon/split clip check + critic checkpoint check + $COLAB_BIN usage)
  1. $COLAB_BIN new $(build_new_args_desc "$GPU") (with fallback across: ${GPU_CANDIDATES[*]})
  2. $COLAB_BIN upload -s $SESSION <tmp>/cs2rl_src.tar.gz /content/cs2rl_src.tar.gz
  3. $COLAB_BIN install -s $SESSION av duckdb editables einops hatchling huggingface-hub pyarrow timm pyyaml tqdm
  4. $COLAB_BIN exec -s $SESSION --timeout 0${ENV_NOTE} -f <setup_vm.py>
     -> extract /content/cs2rl_src.tar.gz -> /content/cs2rl && editable-install cs2rl + CUDA check
EOF
    if [[ "$UPLOAD_CRITIC" -eq 1 ]]; then
        echo "  5. $COLAB_BIN upload -s $SESSION $CRITIC_CKPT $REMOTE_CRITIC_CKPT"
    else
        echo "  5. Skip critic upload (not needed or already remote: $REMOTE_CRITIC_CKPT)"
    fi
    cat <<EOF
  6. $COLAB_BIN exec -s $SESSION --timeout 0${ENV_NOTE} -f <probe_drive.py>
     -> verify ${DRIVE_ROOT}/shards and ${DRIVE_ROOT}/runs writability
     -> if unmounted and drive required: print '$COLAB_BIN drivemount -s $SESSION', poll ${DRIVE_WAIT_SEC}s, else fail
     -> if auto and unmounted: switch immediately to download mode -> $LOCAL_MIRROR_DIR
EOF
    if [[ "$MODE" == "smoke" ]]; then
        cat <<EOF
  7. $COLAB_BIN exec -s $SESSION --timeout 0${ENV_NOTE} -f <remote_runner.py> (mode=smoke, variant=c):
     a) python scripts/pack_shards.py --release recon --split train --maps de_dust2 --max-matches 1 --scenario balanced --window-frames 32 --max-windows 32 --samples-per-shard 8 --width 448 --height 252 --include-vitals --cache-dir /content/cs2rl_work/cache --out-dir /content/cs2rl_work/data/smoke_train
     b) python scripts/pack_shards.py --release recon --split val --maps de_dust2 --max-matches 1 --scenario balanced --window-frames 32 --max-windows 8 --samples-per-shard 8 --width 448 --height 252 --include-vitals --cache-dir /content/cs2rl_work/cache --out-dir /content/cs2rl_work/data/smoke_val
     c) python scripts/train_policy.py --precompute-only --config configs/action_awr.yaml --release recon --split train --map de_dust2 --shards-dir /content/cs2rl_work/data/smoke_train --critic-ckpt $REMOTE_CRITIC_CKPT --adv-sidecar /content/cs2rl_work/runs/$RUN_NAME/advantages_train.parquet --cache-dir /content/cs2rl_work/cache --traj-cache-dir /content/cs2rl_work/cache/stage1_traj --device $REMOTE_DEVICE
     d) python scripts/train_policy.py --config configs/action_awr.yaml --variant c --init-checkpoint none --shards-dir /content/cs2rl_work/data/smoke_train --val-shards-dir /content/cs2rl_work/data/smoke_val --adv-sidecar /content/cs2rl_work/runs/$RUN_NAME/advantages_train.parquet --run-dir /content/cs2rl_work/runs/$RUN_NAME --device $REMOTE_DEVICE --eval-every-steps 1 --batch-size 4 --grad-accum-steps 1 --num-workers 0 --max-steps 20
        -> poll metrics.jsonl >= 2 lines (global_step >= 2) -> os.kill(proc.pid, SIGTERM) -> verify rc=0, preempted=True, latest.pt step>=2
     e) python scripts/train_policy.py ... --resume auto --max-steps <max(6, preempt_step+4)>
        -> verify resumed_from!=null, global_step==target_steps, finite loss, grad_norm>0, 0<ess_ratio<=1, matched/unmatched logged
     f) python scripts/eval_policy.py --checkpoint <best_or_latest.pt> --release recon --split test --maps de_dust2 --allow-test-eval --max-matches 1 --max-rounds 2 --cache-dir /content/cs2rl_work/cache --device $REMOTE_DEVICE --out-dir /content/cs2rl_work/runs/$RUN_NAME/eval --out-prefix policy_eval_report --visualize --num-viz-rounds 1 --video-max-frames 128
EOF
    else
        cat <<EOF
  7. $COLAB_BIN exec -s $SESSION --timeout 0${ENV_NOTE} -f <remote_runner.py> (mode=$MODE, variant=$VARIANT, config=$CONFIG_PATH)
EOF
    fi
    cat <<EOF
  8. Mirror verify:
     - drive mode: verify artifacts under $DRIVE_ROOT
     - download mode: $COLAB_BIN download -s $SESSION /content/cs2rl_mirror_bundle.tar.gz $LOCAL_MIRROR_DIR/cs2rl_mirror_bundle.tar.gz
  9. Trap cleanup:
     - $( [[ "$KEEP_SESSION" -eq 0 ]] && echo "$COLAB_BIN stop -s $SESSION && verify absent in $COLAB_BIN sessions" || echo "--keep-session set; leaving session $SESSION active" )
     - $COLAB_BIN usage (after)
EOF
    exit 0
fi

# ---- Host Preflight (before renting GPU) ----
if [[ ! -x "$COLAB_BIN" ]] && ! command -v "$COLAB_BIN" >/dev/null 2>&1; then
    die "COLAB_BIN not executable or not found: $COLAB_BIN"
fi

HOST_PY="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "$HOST_PY" ]]; then
    HOST_PY="$(command -v python3 || true)"
fi
[[ -n "$HOST_PY" ]] || die "No python interpreter found for host preflight"

echo "[colab_run_stage2] Host preflight (mode=$MODE, variant=$VARIANT, hf_token_set=$HF_TOKEN_SET)"
if [[ "$UPLOAD_CRITIC" -eq 1 ]]; then
    CRITIC_ABS="$CRITIC_CKPT"
    if [[ "$CRITIC_ABS" != /* ]]; then
        CRITIC_ABS="${REPO_ROOT}/${CRITIC_CKPT}"
    fi
    [[ -s "$CRITIC_ABS" ]] || die "Required Stage 1 critic checkpoint missing or empty: $CRITIC_ABS"
    echo "[colab_run_stage2] Verified Stage 1 critic checkpoint: $CRITIC_ABS ($(wc -c < "$CRITIC_ABS" | tr -d ' ') bytes)"
fi

if [[ -f "${REPO_ROOT}/runs/stage1/test_report.md" ]]; then
    echo "[colab_run_stage2] Found Stage 1 test_report.md ($(wc -l < "${REPO_ROOT}/runs/stage1/test_report.md" | tr -d ' ') lines)"
fi

PREFLIGHT_NEED_HF=0
PREFLIGHT_RELEASE="${RELEASE:-}"
PREFLIGHT_MAPS="${MAPS:-}"
PREFLIGHT_SPLITS=""

case "$MODE" in
    smoke)
        PREFLIGHT_NEED_HF=1
        PREFLIGHT_RELEASE="recon"
        PREFLIGHT_MAPS="de_dust2"
        PREFLIGHT_SPLITS="train,val,test"
        ;;
    pack)
        PREFLIGHT_NEED_HF=1
        PREFLIGHT_RELEASE="${RELEASE:-1k}"
        PREFLIGHT_SPLITS="${SPLIT:-train}"
        ;;
    precompute)
        PREFLIGHT_NEED_HF=1
        if [[ -z "$PREFLIGHT_RELEASE" ]]; then
            PREFLIGHT_RELEASE="$("$HOST_PY" -c 'import sys, yaml; cfg=yaml.safe_load(open(sys.argv[1])) or {}; print((cfg.get("data") or {}).get("release", "1k"))' "${REPO_ROOT}/${CONFIG_PATH}")"
        fi
        PREFLIGHT_SPLITS="${SPLIT:-train}"
        ;;
    eval)
        if [[ -n "$RELEASE" || -z "$SHARDS_DIR" ]]; then
            PREFLIGHT_NEED_HF=1
            PREFLIGHT_RELEASE="${RELEASE:-recon}"
            PREFLIGHT_SPLITS="${SPLIT:-val}"
        fi
        ;;
esac

if [[ "$PREFLIGHT_NEED_HF" -eq 1 ]]; then
    PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}" "$HOST_PY" - \
        "$PREFLIGHT_RELEASE" "$PREFLIGHT_SPLITS" "$PREFLIGHT_MAPS" "${REPO_ROOT}/.cache/cs2" <<'PREPY'
import os
import sys
from cs2rl.data.hub import CounterStrikeHub

release = sys.argv[1]
splits = [s.strip() for s in sys.argv[2].split(",") if s.strip()]
maps = [m.strip() for m in sys.argv[3].replace(",", " ").split() if m.strip()]
cache_dir = sys.argv[4]
hf_token = os.environ.get("HF_TOKEN") or None

hub = CounterStrikeHub(release=release, cache_dir=cache_dir, token=hf_token)
df = hub.clips
if maps:
    df = df[df["map"].isin(maps)]
    if df.empty:
        raise SystemExit(f"Preflight failed: no clips for release={release!r}, maps={maps!r}")

for sp in splits:
    sub = df[df["split"] == sp]
    if sub.empty:
        raise SystemExit(f"Preflight failed: 0 clips for release={release!r}, split={sp!r}, maps={maps!r}")
    n_matches = int(sub["match_id"].nunique())
    n_rounds = int(sub.groupby(["match_id", "round_idx"]).ngroups)
    print(
        f"[preflight] release={release} split={sp} maps={maps or ['ALL']}: "
        f"{len(sub)} clips, {n_rounds} rounds, {n_matches} matches",
        flush=True,
    )
PREPY
fi

echo "[colab_run_stage2] Colab usage (before):"
run_colab_sync usage || true

WORK_TMP="$(mktemp -d)"
TAR_PATH="${WORK_TMP}/cs2rl_src.tar.gz"
SETUP_PY="${WORK_TMP}/setup_vm.py"
PROBE_PY="${WORK_TMP}/probe_drive.py"
RUNNER_PY="${WORK_TMP}/remote_runner.py"

echo "[colab_run_stage2] Packaging repository tarball -> $TAR_PATH"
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
    --exclude="*.ckpt" \
    --exclude="*.tar" \
    --exclude="*.tar.gz" \
    --exclude=".DS_Store" \
    -czf "$TAR_PATH" .

SESSION_ATTEMPTED=1
create_ok=0
for cand_gpu in "${GPU_CANDIDATES[@]}"; do
    GPU="$cand_gpu"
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
    echo "[colab_run_stage2] Starting Colab session '$SESSION' (gpu=$GPU, high_mem=$HIGH_MEM, playground=$HAS_PLAYGROUND)"
    if run_colab new "${NEW_ARGS[@]}"; then
        SESSION_CREATED=1
        create_ok=1
        break
    fi
    echo "[colab_run_stage2] WARNING: colab new failed for gpu=$GPU; stopping any partial '$SESSION' before fallback" >&2
    run_colab_sync stop -s "$SESSION" >/dev/null 2>&1 || true
done

if [[ "$create_ok" -ne 1 ]]; then
    die "Failed to create Colab session '$SESSION' across GPU candidates: ${GPU_CANDIDATES[*]}"
fi

echo "[colab_run_stage2] Uploading repo archive to /content/cs2rl_src.tar.gz"
run_colab upload -s "$SESSION" "$TAR_PATH" /content/cs2rl_src.tar.gz

echo "[colab_run_stage2] Installing Stage 2 Colab dependencies"
if ! run_colab install -s "$SESSION" av duckdb editables einops hatchling huggingface-hub pyarrow timm pyyaml tqdm; then
    echo "[colab_run_stage2] WARNING: colab install failed; retrying once after 3s" >&2
    sleep 3
    run_colab install -s "$SESSION" av duckdb editables einops hatchling huggingface-hub pyarrow timm pyyaml tqdm
fi

cat > "$SETUP_PY" <<'PYEOF'
import os
import shutil
import site
import subprocess
import sys
import tarfile

subprocess.run(["python3", "--version"], check=False)
print(f"[setup_vm] sys.executable={sys.executable} version={sys.version.split()[0]}", flush=True)
print(f"[setup_vm] hf_token_set={bool(os.environ.get('HF_TOKEN'))}", flush=True)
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
os.makedirs("/content/cs2rl_work/stage1", exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)
import torch
print(f"[setup_vm] torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"[setup_vm] device={torch.cuda.get_device_name(0)}", flush=True)
PYEOF

echo "[colab_run_stage2] Extracting repo & installing editable cs2rl on VM"
run_colab_exec -f "$SETUP_PY"

if [[ "$UPLOAD_CRITIC" -eq 1 ]]; then
    CRITIC_ABS="$CRITIC_CKPT"
    if [[ "$CRITIC_ABS" != /* ]]; then
        CRITIC_ABS="${REPO_ROOT}/${CRITIC_CKPT}"
    fi
    echo "[colab_run_stage2] Uploading Stage 1 critic -> $REMOTE_CRITIC_CKPT"
    upload_file_to_vm "$CRITIC_ABS" "$REMOTE_CRITIC_CKPT"
fi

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
        for sub in ("shards", "runs"):
            p = pathlib.Path(drive_root) / sub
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
    out="$(run_colab_exec -f "$PROBE_PY" 2>&1 || true)"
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
            echo "[colab_run_stage2] Drive not mounted. Run interactively: $COLAB_BIN drivemount -s $SESSION" >&2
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
                echo "[colab_run_stage2] Drive not mounted; polling up to ${DRIVE_WAIT_SEC}s before falling back to download." >&2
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
    echo "[colab_run_stage2] Active mirror mode: download -> $LOCAL_MIRROR_DIR"
else
    echo "[colab_run_stage2] Active mirror mode: drive -> $DRIVE_ROOT"
fi

UPLOAD_MIRROR_BUNDLE=0
LOCAL_BUNDLE_PATH="${LOCAL_MIRROR_DIR}/cs2rl_mirror_bundle.tar.gz"
if [[ "$ACTIVE_MIRROR_MODE" == "download" && ( "$MODE" == "train" || "$MODE" == "eval" || "$MODE" == "precompute" ) ]]; then
    if [[ -n "$RESUME" || ( "$MODE" == "eval" && -z "$CHECKPOINT" ) ]]; then
        if [[ -f "$LOCAL_BUNDLE_PATH" ]]; then
            echo "[colab_run_stage2] Uploading local mirror bundle for resume/eval: $LOCAL_BUNDLE_PATH"
            upload_file_to_vm "$LOCAL_BUNDLE_PATH" /content/cs2rl_mirror_bundle_in.tar.gz
            UPLOAD_MIRROR_BUNDLE=1
        fi
    fi
fi

export CR_REPO_ROOT="/content/cs2rl"
export CR_WORK_ROOT="/content/cs2rl_work"
export CR_MODE="$MODE"
export CR_VARIANT="$VARIANT"
export CR_CONFIG="$CONFIG_PATH"
export CR_RUN_NAME="$RUN_NAME"
export CR_MIRROR_MODE="$ACTIVE_MIRROR_MODE"
export CR_DRIVE_ROOT="$DRIVE_ROOT"
export CR_REMOTE_DEVICE="$REMOTE_DEVICE"
export CR_MAX_RUNTIME_SEC="$MAX_RUNTIME_SEC"
export CR_IDLE_TIMEOUT_SEC="$IDLE_TIMEOUT_SEC"
export CR_UPLOAD_BUNDLE="$UPLOAD_MIRROR_BUNDLE"
export CR_RELEASE="$RELEASE"
export CR_SPLIT="$SPLIT"
export CR_MAPS="$MAPS"
export CR_MATCH_IDS="$MATCH_IDS"
export CR_MAX_MATCHES="$MAX_MATCHES"
export CR_MAX_WINDOWS="$MAX_WINDOWS"
export CR_WINDOW_FRAMES="$WINDOW_FRAMES"
export CR_SAMPLES_PER_SHARD="$SAMPLES_PER_SHARD"
export CR_SCENARIO="$SCENARIO"
export CR_MULTI_POV="$MULTI_POV"
export CR_MAX_VIEWS="$MAX_VIEWS"
export CR_BACKBONE="$BACKBONE"
export CR_CRITIC_CKPT="$REMOTE_CRITIC_CKPT"
export CR_ADV_SIDECAR="$ADV_SIDECAR"
export CR_INIT_CHECKPOINT="$INIT_CHECKPOINT"
export CR_SHARDS_DIR="$SHARDS_DIR"
export CR_VAL_SHARDS_DIR="$VAL_SHARDS_DIR"
export CR_CHECKPOINT="$CHECKPOINT"
export CR_OUT_DIR="$OUT_DIR"
export CR_OUT_PREFIX="$OUT_PREFIX"
export CR_RESUME="$RESUME"
export CR_MAX_STEPS="$MAX_STEPS"
export CR_EPOCHS="$EPOCHS"
export CR_BATCH_SIZE="$BATCH_SIZE"
export CR_GRAD_ACCUM_STEPS="$GRAD_ACCUM_STEPS"
export CR_NUM_WORKERS="$NUM_WORKERS"
export CR_EVAL_EVERY_STEPS="$EVAL_EVERY_STEPS"
export CR_SAVE_EVERY_SECONDS="$SAVE_EVERY_SECONDS"
export CR_SEED="$SEED"
export CR_MAX_ROUNDS="$MAX_ROUNDS"
export CR_VISUALIZE="$VISUALIZE"
export CR_NUM_VIZ_ROUNDS="$NUM_VIZ_ROUNDS"
export CR_VIDEO_MAX_FRAMES="$VIDEO_MAX_FRAMES"
export CR_ALLOW_TEST_EVAL="$ALLOW_TEST_EVAL"
export CR_CACHE_DIR="$CACHE_DIR"
export CR_TRAJ_CACHE_DIR="$TRAJ_CACHE_DIR"

python3 - "$RUNNER_PY" <<'GENPY'
import json
import os
import sys

out_path = sys.argv[1]
cfg_dict = {
    "repo_root": os.environ["CR_REPO_ROOT"],
    "work_root": os.environ["CR_WORK_ROOT"],
    "mode": os.environ["CR_MODE"],
    "variant": os.environ["CR_VARIANT"],
    "config": os.environ["CR_CONFIG"],
    "run_name": os.environ["CR_RUN_NAME"],
    "mirror_mode": os.environ["CR_MIRROR_MODE"],
    "drive_root": os.environ["CR_DRIVE_ROOT"],
    "remote_device": os.environ["CR_REMOTE_DEVICE"],
    "max_runtime_sec": int(os.environ["CR_MAX_RUNTIME_SEC"]),
    "idle_timeout_sec": int(os.environ["CR_IDLE_TIMEOUT_SEC"]),
    "upload_bundle": os.environ["CR_UPLOAD_BUNDLE"] == "1",
    "release": os.environ["CR_RELEASE"],
    "split": os.environ["CR_SPLIT"],
    "maps": os.environ["CR_MAPS"],
    "match_ids": os.environ["CR_MATCH_IDS"],
    "max_matches": os.environ["CR_MAX_MATCHES"],
    "max_windows": os.environ["CR_MAX_WINDOWS"],
    "window_frames": os.environ["CR_WINDOW_FRAMES"],
    "samples_per_shard": os.environ["CR_SAMPLES_PER_SHARD"],
    "scenario": os.environ["CR_SCENARIO"],
    "multi_pov": os.environ["CR_MULTI_POV"] == "1",
    "max_views": os.environ["CR_MAX_VIEWS"],
    "backbone": os.environ["CR_BACKBONE"],
    "critic_ckpt": os.environ["CR_CRITIC_CKPT"],
    "adv_sidecar": os.environ["CR_ADV_SIDECAR"],
    "init_checkpoint": os.environ["CR_INIT_CHECKPOINT"],
    "shards_dir": os.environ["CR_SHARDS_DIR"],
    "val_shards_dir": os.environ["CR_VAL_SHARDS_DIR"],
    "checkpoint": os.environ["CR_CHECKPOINT"],
    "out_dir": os.environ["CR_OUT_DIR"],
    "out_prefix": os.environ["CR_OUT_PREFIX"],
    "resume": os.environ["CR_RESUME"],
    "max_steps": os.environ["CR_MAX_STEPS"],
    "epochs": os.environ["CR_EPOCHS"],
    "batch_size": os.environ["CR_BATCH_SIZE"],
    "grad_accum_steps": os.environ["CR_GRAD_ACCUM_STEPS"],
    "num_workers": os.environ["CR_NUM_WORKERS"],
    "eval_every_steps": os.environ["CR_EVAL_EVERY_STEPS"],
    "save_every_seconds": os.environ["CR_SAVE_EVERY_SECONDS"],
    "seed": os.environ["CR_SEED"],
    "max_rounds": os.environ["CR_MAX_ROUNDS"],
    "visualize": os.environ["CR_VISUALIZE"] == "1",
    "num_viz_rounds": os.environ["CR_NUM_VIZ_ROUNDS"],
    "video_max_frames": os.environ["CR_VIDEO_MAX_FRAMES"],
    "allow_test_eval": os.environ["CR_ALLOW_TEST_EVAL"] == "1",
    "cache_dir": os.environ["CR_CACHE_DIR"],
    "traj_cache_dir": os.environ["CR_TRAJ_CACHE_DIR"],
}

template = r'''import json
import math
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
print(f"[remote_runner] mode={CFG['mode']} variant={CFG['variant']} hf_token_set={bool(os.environ.get('HF_TOKEN'))}", flush=True)


def _split_list(raw):
    if not raw:
        return []
    return [tok for tok in raw.replace(",", " ").split() if tok]


def _extract_last_json_object(text):
    idx = text.rfind("\n{")
    if idx != -1:
        candidate = text[idx + 1:].strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    for pos in range(len(text) - 1, -1, -1):
        if text[pos] == "{":
            try:
                return json.loads(text[pos:])
            except json.JSONDecodeError:
                continue
    raise ValueError("Could not parse trailing JSON object from command stdout")


def run_with_watchdog(cmd, *, poll_preempt_metrics=None, min_metrics_lines=2):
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
    captured_lines = []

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
                    raw_lines = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if len(raw_lines) >= min_metrics_lines:
                        try:
                            last_step = int(json.loads(raw_lines[-1]).get("step", 0))
                        except Exception:
                            last_step = 0
                        if last_step >= min_metrics_lines:
                            preempt_sent[0] = True
                            print(
                                f"[remote_runner] Observed {len(raw_lines)} lines (step={last_step}) in {mpath}; sending SIGTERM to pid={proc.pid}",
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
        captured_lines.append(item)
        sys.stdout.write(item)
        sys.stdout.flush()

    rc = proc.wait()
    stop_evt.set()
    t_watch.join(timeout=2.0)

    if timed_out_reason[0] is not None:
        raise SystemExit(124)
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return "".join(captured_lines)


def _verify_packed_shard_dir(shard_dir_str, label):
    import av
    import numpy as np
    import pandas as pd

    sdir = pathlib.Path(shard_dir_str)
    mpath = sdir / "manifest.parquet"
    if not mpath.exists() or mpath.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty {label} manifest.parquet: {mpath}")
    mdf = pd.read_parquet(mpath)
    req_cols = ("scenario", "split", "map_name", "start_frame", "start_tick")
    missing_cols = [c for c in req_cols if c not in mdf.columns]
    if missing_cols:
        raise RuntimeError(f"{label} manifest.parquet missing columns {missing_cols}: {list(mdf.columns)}")
    if len(mdf) == 0:
        raise RuntimeError(f"{label} manifest.parquet has 0 rows")

    npz_files = sorted(sdir.glob("shard_*/labels.npz"))
    if not npz_files:
        raise RuntimeError(f"No shard_*/labels.npz found under {sdir}")
    with np.load(npz_files[0]) as npz:
        for req_k in ("vitals", "vitals_valid", "active_weapon_class"):
            if req_k not in npz:
                raise RuntimeError(f"{label} {npz_files[0]} missing required key '{req_k}': {list(npz.keys())}")

    rgb_files = sorted(sdir.glob("shard_*/rgb.mp4"))
    if not rgb_files:
        raise RuntimeError(f"No shard_*/rgb.mp4 found under {sdir}")
    with av.open(str(rgb_files[0])) as container:
        decoded_rgb = sum(1 for _ in container.decode(video=0))
    if decoded_rgb <= 0:
        raise RuntimeError(f"{label} {rgb_files[0]} has 0 decoded video frames")

    print(
        f"[remote_runner] Verified {label}: rows={len(mdf)} shards={len(npz_files)} "
        f"rgb_shards={len(rgb_files)} rgb0_frames={decoded_rgb} cols_ok=True vitals_keys_ok=True",
        flush=True,
    )


if CFG["upload_bundle"] and os.path.exists("/content/cs2rl_mirror_bundle_in.tar.gz"):
    print("[remote_runner] Extracting uploaded mirror bundle into /content/cs2rl_work", flush=True)
    with tarfile.open("/content/cs2rl_mirror_bundle_in.tar.gz", "r:gz") as tf:
        tf.extractall(WORK_ROOT)

mode = CFG["mode"]
variant = CFG["variant"]
config_path = CFG["config"]
run_name = CFG["run_name"]
device = CFG["remote_device"]
mirror_mode = CFG["mirror_mode"]
drive_root = CFG["drive_root"]
cache_dir = CFG["cache_dir"] or f"{WORK_ROOT}/cache"
traj_cache_dir = CFG["traj_cache_dir"] or f"{cache_dir}/stage1_traj"

if mode == "smoke":
    import av
    import pandas as pd
    import torch

    smoke_train_dir = f"{WORK_ROOT}/data/smoke_train"
    smoke_val_dir = f"{WORK_ROOT}/data/smoke_val"
    smoke_run_dir = f"{WORK_ROOT}/runs/{run_name}"
    adv_sidecar = f"{smoke_run_dir}/advantages_train.parquet"
    adv_stats = f"{smoke_run_dir}/advantages_train.stats.json"
    eval_dir = f"{smoke_run_dir}/eval"
    os.makedirs(smoke_run_dir, exist_ok=True)

    # a) Pack smoke_train (32 windows, 8/shard) and smoke_val (8 windows, 8/shard)
    pack_train = [
        sys.executable, "scripts/pack_shards.py",
        "--release", "recon",
        "--split", "train",
        "--maps", "de_dust2",
        "--max-matches", "1",
        "--scenario", "balanced",
        "--window-frames", "32",
        "--max-windows", "32",
        "--samples-per-shard", "8",
        "--width", "448",
        "--height", "252",
        "--include-vitals",
        "--cache-dir", cache_dir,
        "--out-dir", smoke_train_dir,
    ]
    if mirror_mode == "drive":
        pack_train.extend(["--mirror-dir", f"{drive_root}/shards/smoke_train"])
    run_with_watchdog(pack_train)
    _verify_packed_shard_dir(smoke_train_dir, "smoke_train")

    pack_val = [
        sys.executable, "scripts/pack_shards.py",
        "--release", "recon",
        "--split", "val",
        "--maps", "de_dust2",
        "--max-matches", "1",
        "--scenario", "balanced",
        "--window-frames", "32",
        "--max-windows", "8",
        "--samples-per-shard", "8",
        "--width", "448",
        "--height", "252",
        "--include-vitals",
        "--cache-dir", cache_dir,
        "--out-dir", smoke_val_dir,
    ]
    if mirror_mode == "drive":
        pack_val.extend(["--mirror-dir", f"{drive_root}/shards/smoke_val"])
    run_with_watchdog(pack_val)
    _verify_packed_shard_dir(smoke_val_dir, "smoke_val")

    # b) Precompute Stage 1 critic advantages (omit small --batch-size so default 2048 is used)
    precompute_cmd = [
        sys.executable, "scripts/train_policy.py",
        "--precompute-only",
        "--config", "configs/action_awr.yaml",
        "--release", "recon",
        "--split", "train",
        "--map", "de_dust2",
        "--shards-dir", smoke_train_dir,
        "--critic-ckpt", CFG["critic_ckpt"],
        "--adv-sidecar", adv_sidecar,
        "--adv-stats-out", adv_stats,
        "--cache-dir", cache_dir,
        "--traj-cache-dir", traj_cache_dir,
        "--device", device,
    ]
    run_with_watchdog(precompute_cmd)
    if not os.path.exists(adv_sidecar) or os.path.getsize(adv_sidecar) == 0:
        raise RuntimeError(f"Missing or empty advantage sidecar: {adv_sidecar}")
    if not os.path.exists(adv_stats) or os.path.getsize(adv_stats) == 0:
        raise RuntimeError(f"Missing or empty advantage stats JSON: {adv_stats}")
    adv_df = pd.read_parquet(adv_sidecar)
    if len(adv_df) == 0:
        raise RuntimeError(f"Advantage sidecar has 0 rows: {adv_sidecar}")
    print(f"[remote_runner] Verified advantage sidecar: rows={len(adv_df)} stats={pathlib.Path(adv_stats).read_text(encoding='utf-8').strip()}", flush=True)

    # c) Variant (c) smoke training + SIGTERM preemption test
    smoke_bs = CFG["batch_size"] or "4"
    smoke_ga = CFG["grad_accum_steps"] or "1"
    if not CFG["batch_size"] and device == "cuda" and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 20.0:
            smoke_bs = "2"
            if not CFG["grad_accum_steps"]:
                smoke_ga = "2"
            print(f"[remote_runner] Detected {vram_gb:.1f} GiB VRAM; using batch_size={smoke_bs} grad_accum_steps={smoke_ga}", flush=True)

    train_base = [
        sys.executable, "scripts/train_policy.py",
        "--config", "configs/action_awr.yaml",
        "--variant", "c",
        "--init-checkpoint", "none",
        "--shards-dir", smoke_train_dir,
        "--val-shards-dir", smoke_val_dir,
        "--adv-sidecar", adv_sidecar,
        "--adv-stats-out", adv_stats,
        "--run-dir", smoke_run_dir,
        "--device", device,
        "--eval-every-steps", "1",
        "--batch-size", smoke_bs,
        "--grad-accum-steps", smoke_ga,
        "--num-workers", "0",
    ]
    if CFG["backbone"]:
        train_base.extend(["--backbone", CFG["backbone"]])
    if mirror_mode == "drive":
        train_base.extend(["--mirror-dir", f"{drive_root}/runs/{run_name}"])

    metrics_path = f"{smoke_run_dir}/metrics.jsonl"
    preempt_stdout = run_with_watchdog(
        train_base + ["--max-steps", "20"],
        poll_preempt_metrics=metrics_path,
        min_metrics_lines=2,
    )
    preempt_res = _extract_last_json_object(preempt_stdout)
    if preempt_res.get("preempted") is not True:
        raise RuntimeError(f"Expected preempted=True after SIGTERM, got: {preempt_res}")

    latest_ckpt = f"{smoke_run_dir}/latest.pt"
    if not os.path.exists(latest_ckpt):
        raise RuntimeError("latest.pt missing after SIGTERM preemption")
    payload_preempt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    preempt_step = int(payload_preempt["global_step"])
    if preempt_step < 2:
        raise RuntimeError(f"Expected preempt_step >= 2, got {preempt_step}")
    critic_keys = [k for k in payload_preempt.get("model", {}).keys() if "critic" in str(k).lower()]
    if critic_keys:
        raise RuntimeError(f"Unexpected Stage 1 critic keys in policy checkpoint: {critic_keys[:5]}")
    if mirror_mode == "drive":
        drive_latest = f"{drive_root}/runs/{run_name}/latest.pt"
        if not os.path.exists(drive_latest):
            raise RuntimeError(f"Drive mirror latest.pt missing: {drive_latest}")
    print(f"[remote_runner] Verified SIGTERM preemption at global_step={preempt_step}", flush=True)

    # d) Resume with --resume auto
    target_steps = max(6, preempt_step + 4)
    resume_stdout = run_with_watchdog(
        train_base + ["--resume", "auto", "--max-steps", str(target_steps)]
    )
    resume_res = _extract_last_json_object(resume_stdout)
    if not resume_res.get("resumed_from"):
        raise RuntimeError(f"Expected non-null resumed_from, got: {resume_res}")
    if int(resume_res.get("global_step", -1)) != target_steps:
        raise RuntimeError(f"Expected global_step={target_steps}, got: {resume_res}")
    final_metrics = resume_res.get("final_metrics") or {}
    loss_val = final_metrics.get("loss")
    grad_norm_val = final_metrics.get("grad_norm")
    ess_ratio_val = final_metrics.get("ess_ratio")
    if loss_val is None or not math.isfinite(float(loss_val)):
        raise RuntimeError(f"Expected finite loss, got: {final_metrics}")
    if grad_norm_val is None or float(grad_norm_val) <= 0.0:
        raise RuntimeError(f"Expected grad_norm > 0, got: {final_metrics}")
    if ess_ratio_val is None or not (0.0 < float(ess_ratio_val) <= 1.0):
        raise RuntimeError(f"Expected 0 < ess_ratio <= 1, got: {final_metrics}")
    if "matched_frames" not in resume_res or "unmatched_frames" not in resume_res:
        raise RuntimeError(f"Expected matched_frames/unmatched_frames in resume output: {resume_res}")

    payload_resumed = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    if int(payload_resumed["global_step"]) != target_steps:
        raise RuntimeError(f"Expected latest.pt global_step={target_steps}, got {payload_resumed['global_step']}")
    best_ckpt = f"{smoke_run_dir}/best.pt"
    eval_ckpt = best_ckpt if os.path.exists(best_ckpt) else latest_ckpt
    print(
        f"[remote_runner] Verified resume: global_step={target_steps}, loss={loss_val:.4f}, "
        f"grad_norm={grad_norm_val:.4f}, ess_ratio={ess_ratio_val:.4f}, "
        f"matched={resume_res['matched_frames']}, unmatched={resume_res['unmatched_frames']}",
        flush=True,
    )

    # e) Evaluate with scripts/eval_policy.py (without --shards-dir so events_df is populated)
    eval_cmd = [
        sys.executable, "scripts/eval_policy.py",
        "--checkpoint", eval_ckpt,
        "--release", "recon",
        "--split", "test",
        "--maps", "de_dust2",
        "--allow-test-eval",
        "--max-matches", "1",
        "--max-rounds", "2",
        "--cache-dir", cache_dir,
        "--device", device,
        "--out-dir", eval_dir,
        "--out-prefix", "policy_eval_report",
        "--visualize",
        "--num-viz-rounds", "1",
        "--video-max-frames", "128",
    ]
    run_with_watchdog(eval_cmd)

    eval_json = f"{eval_dir}/policy_eval_report.json"
    eval_md = f"{eval_dir}/policy_eval_report.md"
    for req in (eval_json, eval_md):
        if not os.path.exists(req) or os.path.getsize(req) == 0:
            raise RuntimeError(f"Missing or empty eval report: {req}")

    with open(eval_json, encoding="utf-8") as fh:
        report = json.load(fh)
    summary = report.get("summary") or {}
    predictors = report.get("predictors") or {}
    req_predictors = ("stage2_policy", "persistence", "stage2_policy_zero_prev_action")
    req_keys = ("target_dir_acc", "time_to_first_shot_sec", "aim_on_bbox_rate", "window_fire_recall")
    for pname in req_predictors:
        if pname not in summary:
            raise RuntimeError(f"Eval summary missing predictor '{pname}': {list(summary.keys())}")
        psummary = summary[pname]
        pslices = (predictors.get(pname) or {}).get("slices") or {}
        s1 = pslices.get("slice_1_active_duel") or pslices.get("active_duel") or {}
        s2 = pslices.get("slice_2_damage_kill_init") or pslices.get("damage_kill_initiation") or {}
        for k in req_keys:
            if k not in psummary:
                raise RuntimeError(f"Eval summary[{pname}] missing key '{k}'")
            v = psummary[k]
            if v is not None:
                if not math.isfinite(float(v)):
                    raise RuntimeError(f"Non-finite metric {pname}.{k}={v}")
            else:
                if k == "target_dir_acc" and int(s1.get("n_target_dir_frames", 0)) > 0:
                    raise RuntimeError(f"Unexpected None for {pname}.{k} with n_target_dir_frames>0")
                if k == "aim_on_bbox_rate" and int(s2.get("n_aim_on_bbox_frames", 0)) > 0:
                    raise RuntimeError(f"Unexpected None for {pname}.{k} with n_aim_on_bbox_frames>0")
                if k == "window_fire_recall" and int(s2.get("n_events", 0)) > 0:
                    raise RuntimeError(f"Unexpected None for {pname}.{k} with n_events>0")

    mp4s = sorted(pathlib.Path(eval_dir, "videos").glob("*.mp4"))
    if not mp4s:
        raise RuntimeError(f"No overlay MP4 videos found under {eval_dir}/videos")
    with av.open(str(mp4s[0])) as container:
        decoded_frames = sum(1 for _ in container.decode(video=0))
    if decoded_frames <= 0:
        raise RuntimeError(f"Overlay MP4 has 0 decoded video frames: {mp4s[0]}")
    print(f"[remote_runner] Verified eval summary predictors={list(summary.keys())} video={mp4s[0].name} frames={decoded_frames}", flush=True)

    if mirror_mode == "drive":
        drive_run = pathlib.Path(f"{drive_root}/runs/{run_name}")
        drive_eval = drive_run / "eval"
        drive_eval.mkdir(parents=True, exist_ok=True)
        shutil.copy2(adv_sidecar, drive_run / "advantages_train.parquet")
        shutil.copy2(adv_stats, drive_run / "advantages_train.stats.json")
        shutil.copy2(eval_json, drive_eval / "policy_eval_report.json")
        shutil.copy2(eval_md, drive_eval / "policy_eval_report.md")
        drive_vids = drive_eval / "videos"
        drive_vids.mkdir(parents=True, exist_ok=True)
        for mp4 in mp4s:
            shutil.copy2(mp4, drive_vids / mp4.name)

elif mode == "pack":
    out_dir = CFG["shards_dir"] or f"{WORK_ROOT}/data/{run_name}"
    cmd = [
        sys.executable, "scripts/pack_shards.py",
        "--release", CFG["release"] or "1k",
        "--split", CFG["split"] or "train",
        "--scenario", CFG["scenario"] or "balanced",
        "--include-vitals",
        "--cache-dir", cache_dir,
        "--out-dir", out_dir,
    ]
    maps = _split_list(CFG["maps"])
    if maps:
        cmd.append("--maps")
        cmd.extend(maps)
    match_ids = _split_list(CFG["match_ids"])
    if match_ids:
        cmd.append("--match-ids")
        cmd.extend(match_ids)
    if CFG["max_matches"]:
        cmd.extend(["--max-matches", CFG["max_matches"]])
    if CFG["max_windows"]:
        cmd.extend(["--max-windows", CFG["max_windows"]])
    if CFG["window_frames"]:
        cmd.extend(["--window-frames", CFG["window_frames"]])
    if CFG["samples_per_shard"]:
        cmd.extend(["--samples-per-shard", CFG["samples_per_shard"]])
    if CFG["multi_pov"]:
        cmd.append("--multi-pov")
    if CFG["max_views"]:
        cmd.extend(["--max-views", CFG["max_views"]])
    if mirror_mode == "drive":
        cmd.extend(["--mirror-dir", f"{drive_root}/shards/{run_name}"])
    run_with_watchdog(cmd)
    _verify_packed_shard_dir(out_dir, "pack")

elif mode == "precompute":
    run_dir = f"{WORK_ROOT}/runs/{run_name}"
    os.makedirs(run_dir, exist_ok=True)
    adv_sidecar = CFG["adv_sidecar"] or f"{run_dir}/advantages_{CFG['split'] or 'train'}.parquet"
    adv_stats = f"{adv_sidecar}.stats.json" if not adv_sidecar.endswith(".parquet") else adv_sidecar[:-8] + ".stats.json"
    cmd = [
        sys.executable, "scripts/train_policy.py",
        "--precompute-only",
        "--config", config_path,
        "--critic-ckpt", CFG["critic_ckpt"],
        "--adv-sidecar", adv_sidecar,
        "--adv-stats-out", adv_stats,
        "--split", CFG["split"] or "train",
        "--cache-dir", cache_dir,
        "--traj-cache-dir", traj_cache_dir,
        "--device", device,
    ]
    if CFG["release"]:
        cmd.extend(["--release", CFG["release"]])
    if CFG["shards_dir"]:
        cmd.extend(["--shards-dir", CFG["shards_dir"]])
    maps = _split_list(CFG["maps"])
    if len(maps) > 1:
        raise ValueError(f"--mode precompute only supports a single map (--map), got: {maps}")
    if maps:
        cmd.extend(["--map", maps[0]])
    if CFG["max_matches"]:
        cmd.extend(["--max-matches", CFG["max_matches"]])
    run_with_watchdog(cmd)
    if mirror_mode == "drive":
        drive_run = pathlib.Path(f"{drive_root}/runs/{run_name}")
        drive_run.mkdir(parents=True, exist_ok=True)
        shutil.copy2(adv_sidecar, drive_run / pathlib.Path(adv_sidecar).name)
        if os.path.exists(adv_stats):
            shutil.copy2(adv_stats, drive_run / pathlib.Path(adv_stats).name)

elif mode == "train":
    shards_dir = CFG["shards_dir"] or f"{WORK_ROOT}/data/{run_name}"
    run_dir = f"{WORK_ROOT}/runs/{run_name}"
    cmd = [
        sys.executable, "scripts/train_policy.py",
        "--config", config_path,
        "--variant", variant,
        "--shards-dir", shards_dir,
        "--run-dir", run_dir,
        "--device", device,
    ]
    if CFG["val_shards_dir"]:
        cmd.extend(["--val-shards-dir", CFG["val_shards_dir"]])
    if CFG["adv_sidecar"]:
        cmd.extend(["--adv-sidecar", CFG["adv_sidecar"]])
    if CFG["init_checkpoint"]:
        cmd.extend(["--init-checkpoint", CFG["init_checkpoint"]])
    if CFG["backbone"]:
        cmd.extend(["--backbone", CFG["backbone"]])
    if CFG["resume"]:
        cmd.extend(["--resume", CFG["resume"]])
    if CFG["max_steps"]:
        cmd.extend(["--max-steps", CFG["max_steps"]])
    if CFG["epochs"]:
        cmd.extend(["--epochs", CFG["epochs"]])
    if CFG["batch_size"]:
        cmd.extend(["--batch-size", CFG["batch_size"]])
    if CFG["grad_accum_steps"]:
        cmd.extend(["--grad-accum-steps", CFG["grad_accum_steps"]])
    if CFG["num_workers"]:
        cmd.extend(["--num-workers", CFG["num_workers"]])
    if CFG["eval_every_steps"]:
        cmd.extend(["--eval-every-steps", CFG["eval_every_steps"]])
    if CFG["save_every_seconds"]:
        cmd.extend(["--save-every-seconds", CFG["save_every_seconds"]])
    if CFG["seed"]:
        cmd.extend(["--seed", CFG["seed"]])
    if mirror_mode == "drive":
        cmd.extend(["--mirror-dir", f"{drive_root}/runs/{run_name}"])
    run_with_watchdog(cmd)

elif mode == "eval":
    ckpt = CFG["checkpoint"] or f"{WORK_ROOT}/runs/{run_name}/best.pt"
    if not os.path.exists(ckpt) and os.path.exists(f"{WORK_ROOT}/runs/{run_name}/latest.pt"):
        ckpt = f"{WORK_ROOT}/runs/{run_name}/latest.pt"
    out_dir = CFG["out_dir"] or f"{WORK_ROOT}/runs/{run_name}/eval"
    out_prefix = CFG["out_prefix"] or "policy_eval_report"
    cmd = [
        sys.executable, "scripts/eval_policy.py",
        "--checkpoint", ckpt,
        "--cache-dir", cache_dir,
        "--device", device,
        "--out-dir", out_dir,
        "--out-prefix", out_prefix,
    ]
    if CFG["shards_dir"]:
        cmd.extend(["--shards-dir", CFG["shards_dir"]])
    if CFG["release"]:
        cmd.extend(["--release", CFG["release"]])
    if CFG["split"]:
        cmd.extend(["--split", CFG["split"]])
    if CFG["allow_test_eval"]:
        cmd.append("--allow-test-eval")
    maps = _split_list(CFG["maps"])
    if maps:
        cmd.append("--maps")
        cmd.extend(maps)
    if CFG["max_matches"]:
        cmd.extend(["--max-matches", CFG["max_matches"]])
    if CFG["max_rounds"]:
        cmd.extend(["--max-rounds", CFG["max_rounds"]])
    if CFG["visualize"]:
        cmd.append("--visualize")
    if CFG["num_viz_rounds"]:
        cmd.extend(["--num-viz-rounds", CFG["num_viz_rounds"]])
    if CFG["video_max_frames"]:
        cmd.extend(["--video-max-frames", CFG["video_max_frames"]])
    run_with_watchdog(cmd)
    if mirror_mode == "drive":
        drive_eval = pathlib.Path(f"{drive_root}/runs/{run_name}/eval")
        drive_eval.mkdir(parents=True, exist_ok=True)
        for src_p in pathlib.Path(out_dir).rglob("*"):
            if src_p.is_file():
                rel = src_p.relative_to(out_dir)
                dst = drive_eval / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst)

if mirror_mode == "download":
    bundle_path = "/content/cs2rl_mirror_bundle.tar.gz"
    manifest_path = "/content/cs2rl_mirror_manifest.json"
    print(f"[remote_runner] Creating download mirror bundle -> {bundle_path}", flush=True)

    work_p = pathlib.Path(WORK_ROOT)
    runs_p = work_p / "runs"
    eval_out_p = pathlib.Path(out_dir).resolve() if mode == "eval" else None
    eval_custom_outside_runs = False
    if mode == "eval" and eval_out_p is not None and eval_out_p.exists():
        try:
            eval_out_p.relative_to(runs_p.resolve())
        except ValueError:
            eval_custom_outside_runs = True

    def _tar_filter(tarinfo):
        if mode == "smoke" and tarinfo.name.endswith(".pt") and os.path.basename(tarinfo.name).startswith("step_"):
            return None
        if eval_custom_outside_runs and (
            tarinfo.name == f"runs/{run_name}/eval"
            or tarinfo.name.startswith(f"runs/{run_name}/eval/")
        ):
            return None
        return tarinfo

    with tarfile.open(bundle_path, "w:gz") as tf:
        if runs_p.exists():
            tf.add(runs_p, arcname="runs", filter=_tar_filter)
        if eval_custom_outside_runs and eval_out_p is not None:
            tf.add(eval_out_p, arcname=f"runs/{run_name}/eval")

        data_p = work_p / "data"
        if data_p.exists():
            for split_dir in sorted(data_p.iterdir()):
                if not split_dir.is_dir():
                    continue
                if mode in ("pack", "smoke"):
                    tf.add(split_dir, arcname=str(split_dir.relative_to(work_p)))
                else:
                    for mf in sorted(split_dir.glob("manifest.*")):
                        tf.add(mf, arcname=str(mf.relative_to(work_p)))
                    shard_dirs = sorted(p for p in split_dir.glob("shard_*") if p.is_dir())
                    if shard_dirs:
                        for req_name in ("labels.npz", "rgb.mp4"):
                            sample_p = shard_dirs[0] / req_name
                            if sample_p.exists():
                                tf.add(sample_p, arcname=str(sample_p.relative_to(work_p)))
        if mode == "pack":
            pack_out_p = pathlib.Path(out_dir).resolve()
            if pack_out_p.exists():
                in_data = False
                if data_p.exists():
                    try:
                        pack_out_p.relative_to(data_p.resolve())
                        in_data = True
                    except ValueError:
                        in_data = False
                if not in_data:
                    tf.add(pack_out_p, arcname=f"data/{run_name}")
    if not os.path.exists(bundle_path) or os.path.getsize(bundle_path) == 0:
        raise RuntimeError("Failed to create non-empty mirror bundle")

    total_bytes = os.path.getsize(bundle_path)
    chunk_bytes = 12 * 1024 * 1024
    if total_bytes <= chunk_bytes:
        chunks = [bundle_path]
    else:
        chunks = []
        idx = 0
        with open(bundle_path, "rb") as src_fh:
            while True:
                buf = src_fh.read(chunk_bytes)
                if not buf:
                    break
                cpath = f"/content/.cs2rl_dl_chunk_{idx:04d}"
                pathlib.Path(cpath).write_bytes(buf)
                chunks.append(cpath)
                idx += 1
        os.remove(bundle_path)
        print(f"[remote_runner] Split download bundle ({total_bytes} bytes) into {len(chunks)} chunks", flush=True)
    pathlib.Path(manifest_path).write_text(
        json.dumps({"total_bytes": total_bytes, "chunks": chunks}),
        encoding="utf-8",
    )
'''

with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(template.replace("__CFG_JSON_STR__", json.dumps(json.dumps(cfg_dict))))
GENPY

echo "[colab_run_stage2] Running remote Colab workload (mode=$MODE, variant=$VARIANT, run_name=$RUN_NAME, gpu=$GPU)"
run_colab_exec -f "$RUNNER_PY"

if [[ "$ACTIVE_MIRROR_MODE" == "download" ]]; then
    echo "[colab_run_stage2] Downloading mirror bundle -> $LOCAL_BUNDLE_PATH"
    DL_MANIFEST="${WORK_TMP}/dl_manifest.json"
    run_colab download -s "$SESSION" /content/cs2rl_mirror_manifest.json "$DL_MANIFEST"
    [[ -s "$DL_MANIFEST" ]] || die "Downloaded mirror manifest missing or empty: $DL_MANIFEST"

    DL_CHUNK_DIR="${WORK_TMP}/dl_chunks"
    mkdir -p "$DL_CHUNK_DIR"
    mapfile_chunks=()
    while IFS= read -r chunk_line; do
        [[ -n "$chunk_line" ]] || continue
        mapfile_chunks+=("$chunk_line")
    done < <(python3 -c 'import json, sys; m=json.load(open(sys.argv[1])); print("\n".join(m["chunks"]))' "$DL_MANIFEST")
    EXPECTED_BUNDLE_BYTES="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["total_bytes"])' "$DL_MANIFEST")"

    if [[ ${#mapfile_chunks[@]} -eq 0 ]]; then
        die "Downloaded mirror manifest contains 0 chunks: $DL_MANIFEST"
    fi

    local_chunks=()
    c_idx=0
    for rchunk in ${mapfile_chunks[@]+"${mapfile_chunks[@]}"}; do
        lchunk="${DL_CHUNK_DIR}/chunk_$(printf '%04d' "$c_idx")"
        run_colab download -s "$SESSION" "$rchunk" "$lchunk"
        local_chunks+=("$lchunk")
        c_idx=$((c_idx + 1))
    done

    python3 - "$LOCAL_BUNDLE_PATH" "$EXPECTED_BUNDLE_BYTES" ${local_chunks[@]+"${local_chunks[@]}"} <<'JOINPY'
import os
import pathlib
import sys

dst = pathlib.Path(sys.argv[1])
expected = int(sys.argv[2])
chunks = [pathlib.Path(p) for p in sys.argv[3:]]
tmp = dst.with_suffix(dst.suffix + ".part")
written = 0
with tmp.open("wb") as out_fh:
    for p in chunks:
        data = p.read_bytes()
        out_fh.write(data)
        written += len(data)
if written != expected:
    raise SystemExit(f"Downloaded bundle byte mismatch: {written} != {expected}")
os.replace(tmp, dst)
print(f"[colab_run_stage2] Assembled mirror bundle -> {dst} ({written} bytes)")
JOINPY
    rm -rf "$DL_CHUNK_DIR"

    [[ -s "$LOCAL_BUNDLE_PATH" ]] || die "Downloaded mirror bundle is missing or empty: $LOCAL_BUNDLE_PATH"
    tar -xzf "$LOCAL_BUNDLE_PATH" -C "$LOCAL_MIRROR_DIR"

    if [[ "$MODE" == "smoke" ]]; then
        for req_rel in \
            "data/smoke_train/manifest.parquet" \
            "data/smoke_train/shard_00000/labels.npz" \
            "data/smoke_train/shard_00000/rgb.mp4" \
            "data/smoke_val/manifest.parquet" \
            "data/smoke_val/shard_00000/labels.npz" \
            "data/smoke_val/shard_00000/rgb.mp4" \
            "runs/${RUN_NAME}/advantages_train.parquet" \
            "runs/${RUN_NAME}/advantages_train.stats.json" \
            "runs/${RUN_NAME}/latest.pt" \
            "runs/${RUN_NAME}/best.pt" \
            "runs/${RUN_NAME}/metrics.jsonl" \
            "runs/${RUN_NAME}/eval/policy_eval_report.json" \
            "runs/${RUN_NAME}/eval/policy_eval_report.md"
        do
            [[ -s "${LOCAL_MIRROR_DIR}/${req_rel}" ]] || die "Mirror missing ${req_rel}"
        done
        compgen -G "${LOCAL_MIRROR_DIR}/runs/${RUN_NAME}/eval/videos/*.mp4" >/dev/null || die "Mirror missing eval/videos/*.mp4"
    elif [[ "$MODE" == "pack" ]]; then
        pack_rel="data/${RUN_NAME}"
        if [[ -n "$SHARDS_DIR" ]]; then
            clean_shards_dir="${SHARDS_DIR%/}"
            if [[ "$clean_shards_dir" == /content/cs2rl_work/data/* ]]; then
                pack_rel="${clean_shards_dir#/content/cs2rl_work/}"
            fi
        fi
        for req_rel in \
            "${pack_rel}/manifest.parquet" \
            "${pack_rel}/shard_00000/labels.npz" \
            "${pack_rel}/shard_00000/rgb.mp4"
        do
            [[ -s "${LOCAL_MIRROR_DIR}/${req_rel}" ]] || die "Mirror missing ${req_rel}"
        done
    elif [[ "$MODE" == "train" ]]; then
        [[ -s "${LOCAL_MIRROR_DIR}/runs/${RUN_NAME}/latest.pt" ]] || die "Mirror missing runs/${RUN_NAME}/latest.pt"
    elif [[ "$MODE" == "precompute" ]]; then
        compgen -G "${LOCAL_MIRROR_DIR}/runs/${RUN_NAME}/*.parquet" >/dev/null || die "Mirror missing precomputed parquet"
    elif [[ "$MODE" == "eval" ]]; then
        eval_prefix="${OUT_PREFIX:-policy_eval_report}"
        eval_rel="runs/${RUN_NAME}/eval"
        if [[ -n "$OUT_DIR" ]]; then
            clean_out_dir="${OUT_DIR%/}"
            if [[ "$clean_out_dir" == /content/cs2rl_work/runs/* ]]; then
                eval_rel="${clean_out_dir#/content/cs2rl_work/}"
            fi
        fi
        [[ -s "${LOCAL_MIRROR_DIR}/${eval_rel}/${eval_prefix}.json" ]] || die "Mirror missing ${eval_rel}/${eval_prefix}.json"
    fi
    echo "[colab_run_stage2] Mirror bundle verified in $LOCAL_MIRROR_DIR"
fi

echo "[colab_run_stage2] Completed mode=$MODE variant=$VARIANT session=$SESSION"
