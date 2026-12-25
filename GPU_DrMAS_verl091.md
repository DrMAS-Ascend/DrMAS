# DrMAS 数学训练复现指南 · 单机四卡 GPU

本指南对应 [OrangeLLM/verl 的 GPU_DrMAS_verl091 分支](https://github.com/OrangeLLM/verl/tree/GPU_DrMAS_verl091)，以四张 H200 为参考。Solver 与 Verifier 分别从同一份 Qwen3-4B 权重初始化，独立更新。目标是训练到 **Step 200**，然后用这一步的两个 Actor 做全量评测。

首次运行按第 1–5 节操作。训练中断时使用第 6 节，完成后使用第 7 节。所有命令均在 Linux Bash 中执行。不同硬件、算子和数据版本可能导致曲线有差异。

## 1. 获取代码和准备环境

参考环境为 Linux x86_64、Python 3.12.13、CUDA 13.0、PyTorch 2.11.0+cu130、vLLM 0.23.0、FlashAttention 2.8.3.post2。需要可用的 NVIDIA 驱动、Git、Bash、flock 和 Python venv。容器中要能看到分配的四张卡，并为 Ray 预留足够的共享内存和磁盘空间。

```bash
git clone --branch GPU_DrMAS_verl091 --single-branch https://github.com/OrangeLLM/verl.git
cd verl
git rev-parse HEAD
nvidia-smi
command -v flock
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install setuptools==80.10.2 wheel==0.48.0 packaging==26.4 ninja psutil
python -m pip install --no-build-isolation flash_attn==2.8.3.post2
python -m pip install -r requirements-gpu.txt
python -m pip check
```

[requirements-gpu.txt](requirements-gpu.txt) 记录了参考环境的软件包版本。请单独使用这份清单，避免再叠加通用开发依赖或另装 PyPI 的 verl。没有匹配的 FlashAttention wheel 时，源码编译还需要 CUDA 13 开发工具链（含 `nvcc`）和 C++ 编译器。若编译占用过多主机内存，可在安装命令前加 `MAX_JOBS=4`。

## 2. 设置四卡和目录

**每次新开终端**，先进入仓库根目录，再执行下方配置。示例使用当前环境可见的 0–3 卡。若宿主机分配了 4–7 卡且未重映射，改为 `4,5,6,7`。调度器已经设置可见卡时保留分配结果。训练脚本不会检查卡是否空闲。

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONPATH="$PWD:$PWD/drmas_math${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH="$PWD/models/Qwen3-4B"
export DATA_DIR="$HOME/data/drmas_math"
export RUNS="$PWD/runs"
export CKPT_ROOT="$RUNS/checkpoints"
export TENSORBOARD_ROOT="$RUNS/tensorboard_log"
export RUN_ID=math-01
export EXP=drmas_shareFalse_qwen3_4b_qwen3_4b
export CKPT="$CKPT_ROOT/DrMAS_math/$EXP/$RUN_ID"
export TB="$TENSORBOARD_ROOT/$EXP/$RUN_ID"
mkdir -p "$DATA_DIR" "$RUNS/log"
unset DUMP_ROLLOUT
python - <<'PY'
import torch, vllm, vllm._C, flash_attn, verl
print("verl", verl.__file__)
print("torch", torch.__version__, "CUDA", torch.version.cuda)
print("vLLM", vllm.__version__, "FlashAttention", flash_attn.__version__)
assert torch.cuda.is_available() and torch.cuda.device_count() == 4, "请检查可见 GPU"
for i in range(4):
    print(i, torch.cuda.get_device_name(i))
PY
```

确认 `verl.__file__` 指向本仓库。可将模型、数据和输出放在其他磁盘。保留模型目录末级名称 `Qwen3-4B`，脚本会据此生成实验名。更换 run ID 后重新执行本节，刷新 `CKPT` 和 `TB`。同一实验全程使用相同的目录、模型、数据和卡数。

## 3. 下载 Qwen3-4B 和数据集

首次下载需要能访问 Hugging Face。已有完整本地模型时可跳过模型下载。两个角色共用这一份初始文件。

```bash
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3-4B", local_dir=os.environ["MODEL_PATH"])
PY
ls "$MODEL_PATH/config.json" "$MODEL_PATH"/*.safetensors
```

[预处理脚本](drmas_math/data_preprocess/drmas_math.py) 会自动下载下表中的数据。需要提前下载时，可先执行下面的命令填充 Hugging Face 缓存。两次运行应使用同一个用户和缓存目录。

| 用途 | 数据集 | split |
|---|---|---|
| 训练 | [DAPO-Math · aaabiao/dapo_filter](https://huggingface.co/datasets/aaabiao/dapo_filter) | train |
| 验证、测试 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | test |
| 验证、测试 | [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | train |
| 验证、测试 | [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025) | train |
| 测试 | [AMC-23](https://huggingface.co/datasets/knoveleng/AMC-23) | train |
| 测试 | [Minerva Math](https://huggingface.co/datasets/zwhe99/simplerl-minerva-math) | test |
| 测试 | [OlympiadBench](https://huggingface.co/datasets/realtreetune/olympiadbench) | test |

```bash
python - <<'PY'
from datasets import load_dataset
for repo, split in [
    ("aaabiao/dapo_filter", "train"),
    ("HuggingFaceH4/MATH-500", "test"),
    ("HuggingFaceH4/aime_2024", "train"),
    ("MathArena/aime_2025", "train"),
    ("knoveleng/AMC-23", "train"),
    ("zwhe99/simplerl-minerva-math", "test"),
    ("realtreetune/olympiadbench", "test"),
]:
    ds = load_dataset(repo, split=split)
    print(repo, split, len(ds), ds._fingerprint)
PY
```

## 4. 预处理和校验

```bash
python drmas_math/data_preprocess/drmas_math.py --local_dir "$DATA_DIR"
```

如果已有原始 DAPO 训练 Parquet，可以在上面命令后追加 `--train_parquet "$HOME/data/dapo_filter/train.parquet"`。这个参数只替代训练集下载，六个评测集仍由脚本加载。预处理会写入同名文件，续训时直接复用原文件。

| 生成文件 | 用途 |
|---|---|
| `train.parquet` | DAPO-Math 训练集 |
| `test_sampled.parquet` | MATH-500 前 50 题、AIME 2024 和 2025 各 30 题，共 110 题 |
| `test.parquet` | 六个完整评测集，不含 DAPO 训练集 |

```bash
python - <<'PY'
import os
from pathlib import Path
import pyarrow.parquet as pq
root = Path(os.environ["DATA_DIR"])
for name in ("train", "test_sampled", "test"):
    f = pq.ParquetFile(root / (name + ".parquet"))
    n = f.metadata.num_rows
    print(name, n)
    assert n > 0 and {"prompt", "reward_model", "env_kwargs"} <= set(f.schema_arrow.names)
    if name == "test_sampled":
        assert n == 110, "请检查数据集版本和 split"
PY
sha256sum "$DATA_DIR"/{train,test_sampled,test}.parquet > "$RUNS/log/$RUN_ID.data.sha256"
git rev-parse HEAD > "$RUNS/log/$RUN_ID.commit"
```

为了让不同机器读取完全相同的数据，建议直接复制这三份 Parquet 和模型快照，并保留校验记录。上游下载默认取当前版本。

## 5. 从头训练 200 步

[run_math.sh](drmas_math/run_math.sh) 在启动时先验证一次，此后每 10 步验证并保存 checkpoint。验证进度先于训练 Step 1 出现是正常现象。

| 参数 | 默认值 |
|---|---|
| 算法 | GRPO，按 Agent 分组计算优势，Solver 与 Verifier 不共享训练权重 |
| 每步题数 / 每题轨迹数 | 32 / 8 |
| 两个 Actor 的学习率 | 均为 1e-6 |
| 最大 Prompt / Response | 8192 / 4096 tokens |
| Solver–Verifier 最大交互轮数 | 2 |
| Actor 单卡微批次 / Log-prob 单卡微批次 | [1, 1] / 1 |
| 设备 / vLLM TP | 单机 4 卡 / 1 |
| 训练上限 | 2 epochs，显式设置 total_training_steps=200 |
| 输出 | Console、TensorBoard、checkpoint。默认关闭 rollout 缓存、JSONL 和布局记录 |

首次训练请选择未使用的 `RUN_ID`。下方命令会拒绝复用已有的 checkpoint 目录，避免误续训。

```bash
if [[ ! -e "$CKPT" ]]; then
    nohup bash drmas_math/run_math.sh train --run-id "$RUN_ID" \
        > "$RUNS/log/$RUN_ID.train.log" 2>&1 &
    echo "PID=$!"
else
    echo "已有同名目录。请换 RUN_ID 或按第 6 节续训。"
fi
```

查看进度时可用 `tail -f "$RUNS/log/$RUN_ID.train.log"`。按 Ctrl+C 只退出日志查看。TensorBoard 可在另一个已完成第 2 节配置的终端中启动。

```bash
tensorboard --logdir "$TB" --host 127.0.0.1 --port 6006
```

在同一机器打开 <http://127.0.0.1:6006>。远程机器可通过 SSH 转发 6006 端口。脚本设置 `max_actor_ckpt_to_keep=1`，需要保留特定中间步骤时及时另行归档。

## 6. 中断后续训

确认原任务已经退出。新终端先执行第 2 节，使用原来的 `RUN_ID`。以下函数只检查进度文件、两个角色目录和 DataLoader 状态是否存在，分片内容仍由训练程序加载时校验。**第 7 节也需要此函数。**

```bash
check_step() {
    local step folder
    step=$(cat "$CKPT/latest_checkpointed_iteration.txt") || return 1
    [[ "$step" =~ ^[1-9][0-9]*$ ]] || return 1
    folder="$CKPT/global_step_$step"
    [[ -s "$folder/data.pt" && -d "$folder/actor/Qwen3-4B_Solver Agent" &&
       -d "$folder/actor/Qwen3-4B_Verifier Agent" ]] || return 1
    printf '%s\n' "$step"
}
```

只有需要继续训练时才执行下方命令。脚本使用 `resume_mode=auto`，总目标仍为 200 步。例如从第 120 步恢复，剩余 80 步。

```bash
if step=$(check_step) && (( step < 200 )) && sha256sum -c "$RUNS/log/$RUN_ID.data.sha256"; then
    nohup bash drmas_math/run_math.sh train --run-id "$RUN_ID" \
        >> "$RUNS/log/$RUN_ID.train.log" 2>&1 &
    echo "从 Step $step 恢复，PID=$!"
else
    echo "请核对 checkpoint、训练数据和进度。已到 Step 200 时直接评测。"
fi
```

在日志中确认 `Resuming from .../global_step_N` 和 `Setting global step to N`。如果出现 `Training from scratch`，请检查模型目录名、run ID 和 checkpoint 根目录。首次保存前中断时没有恢复点，可用新 ID 从头启动。

## 7. 对 Step 200 做全量评测

等待训练进程退出，避免同一个 run ID 的文件锁冲突。新终端先执行第 2 节和第 6 节的 `check_step` 函数定义。评测会自动查找最新 checkpoint。如果找不到，程序可能使用初始权重。下面的检查只允许最新步骤为 200 时启动。

```bash
if step=$(check_step) && [[ "$step" == 200 ]] && sha256sum -c "$RUNS/log/$RUN_ID.data.sha256"; then
    nohup bash drmas_math/run_math.sh eval --run-id "$RUN_ID" \
        > "$RUNS/log/$RUN_ID.eval-step200.log" 2>&1 &
    echo "评测 Step 200，PID=$!"
else
    echo "未通过 Step 200 或数据校验，未启动评测。"
fi
```

`eval` 模式加载两个 Actor，在 `test.parquet` 上每题采样 16 次，验证批量为 64。评测完成后退出，不更新模型。请确认日志中有 `Resuming from .../global_step_200` 和 `Initial validation metrics`。后者是评测入口输出的指标名称。

```bash
grep -E 'Resuming from|Setting global step|Training from scratch|pass@16|avg@16' \
    "$RUNS/log/$RUN_ID.eval-step200.log"
```

| 结果 | 查看位置 |
|---|---|
| 训练日志 / 评测日志 | `$RUNS/log/$RUN_ID.train.log` / `$RUNS/log/$RUN_ID.eval-step200.log` |
| 两个角色的模型与优化器分片 | `$CKPT/global_step_200/actor/` |
| DataLoader 状态 | `$CKPT/global_step_200/data.pt` |
| 训练 / 评测 TensorBoard | `$TB` / `$TB/eval` |
| 总体和分数据集指标 | `val/pass@16`、`val/avg@16`、`val/<数据集>/pass@16`、`val/<数据集>/avg@16` |

按题计算时，pass@16 表示 16 次中至少答对一次的题目占比，avg@16 表示每题 16 次的平均正确率再对题目取平均。比较结果时应对齐评测集和采样次数，训练期间 110 题的单次采样指标不能直接替代全量评测。
