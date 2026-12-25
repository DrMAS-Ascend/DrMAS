# Shared by run_math.sh and run_math_NPU.sh. Activate your environment first.
# Relative overrides resolve from the directory where you launch the script.
# Example: MODEL_PATH=./models/Qwen3-4B DATA_DIR=./data RUNS=./runs \
#   bash drmas_math/run_math.sh train --run-id math-01
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
absolute_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}
MODEL_PATH=$(absolute_path "${MODEL_PATH:-$repo_root/models/Qwen3-4B}")
MODEL_PATH=${MODEL_PATH%/}
DATA_DIR=$(absolute_path "${DATA_DIR:-$HOME/data/drmas_math}")
RUNS=$(absolute_path "${RUNS:-$repo_root/runs}")
CKPT_ROOT=$(absolute_path "${CKPT_ROOT:-$RUNS/checkpoints}")
if [[ -n ${TENSORBOARD_ROOT:-} ]]; then
    TENSORBOARD_ROOT=$(absolute_path "$TENSORBOARD_ROOT")
elif [[ -n ${TB_ROOT:-} && ${TRAINER_DEVICE:-} == npu ]]; then
    TENSORBOARD_ROOT=$(absolute_path "$TB_ROOT")
fi
TRAIN_DATA="$DATA_DIR/train.parquet"
# Hydra changes the working directory in some configurations. Pass absolute inputs.
check_math_inputs() {
    local f
    for f in "$MODEL_PATH/config.json" "$TRAIN_DATA" "$VAL_DATA"; do
        if [[ ! -f "$f" || ! -r "$f" ]]; then
            echo "Missing or unreadable file: $f. Set MODEL_PATH and DATA_DIR." >&2
            return 1
        fi
    done
}
cd -- "$repo_root"
export PYTHONPATH="$repo_root:$repo_root/drmas_math${PYTHONPATH:+:$PYTHONPATH}"
model_ids=$(python3 -c 'import json, sys; print(json.dumps([sys.argv[1]] * 2, ensure_ascii=False))' "$MODEL_PATH")
