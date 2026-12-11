# DP-ATS

本课程项目测量单卡长上下文推理的首 token 延迟与生成质量。报告包含 Qwen2.5-7B-Instruct 在 NVIDIA H800 上的六方法对照、CPU 单核性能计数和 DP 正确性验证。[研究报告 PDF](研究报告.pdf) · [Markdown 与四张原图](研究报告.md)

## 报告与源码对照

| 报告中的实验 | 实现与结果 |
|---|---|
| 草稿模型 8 步前瞻打分、分块、Top-K 与优化 DP | [前瞻 Worker](course_run/speculative_prefill/vllm_patch/worker/look_ahead_spec_worker.py)、[选块与 NumPy 求解器](course_run/speculative_prefill/vllm_patch/worker/token_selection.py) |
| 原版 DP 对照、稀疏 RoPE 与 KV 长度 | [枚举求解器](course_run/reference_selection.py)、[输入重建](course_run/speculative_prefill/vllm_patch/data/input_builder.py)、[vLLM 修改文件](course_run/vllm_overlay/vllm/) |
| Full、Top-K、两版 DP、Sentence RAG、LLMLingua-2 | [统一计时、逐步冒烟断言及输出记录](course_run/benchmark.py)、[外部压缩器](course_run/task_selection/external_baselines/compress.py)、[英文问答六方法结果](course_run/task_selection/qa_f1/secondary/summary_all6.csv) |
| 原始输入、抽题与留出实验 | [首轮输入准备](course_run/prepare.py)、[六任务筛选](course_run/task_selection/select_tasks.py)、[英文问答留出](course_run/task_selection/qa_f1/evaluate.py) |
| 形式化、穷举及性质验证、CPU 扩展与 perf、逐题核对与绘图 | [分析源码及结果](course_run/analysis/)、[图表](course_run/figures/) |

## 从随库记录复算报告

在仓库根目录操作，使用 Linux x86_64、Python 3.10 和 Noto Sans CJK 字体。命令会写入当前副本中的派生结果。保留原始实测记录作对照时，请在新的克隆副本中重测。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.4.0'
python -m pip install -r requirements.txt
bash reproduce_all.sh --audit-only
```

这会直接调用报告的两个求解器，执行 SymPy 递推证明、2,200 组小规模穷举和 500 组性质测试，并从随库逐请求记录重算质量与延迟，核对 72 对请求的位置哈希和输出 token，重绘四张图。

## 重新测量 CPU 和 GPU

**CPU。** 使用上述环境，安装与内核匹配的 Linux perf 及 taskset，确认当前用户有权采集硬件事件。脚本优先绑定 CPU 36，可用 `PREFILL_PIN_CPU` 指定允许使用的逻辑 CPU。单核扩展曲线覆盖 64–1,833 块，并在 512 块下测量硬件计数。

```bash
perf stat -e cycles,instructions,L1-dcache-load-misses -- true
bash reproduce_all.sh --verify-only
```

**GPU 环境。** 全流程使用一张空闲的 H800 SXM 80 GB、支持 CUDA 12.1 的驱动，以及上述 CPU perf 条件。准备阶段需联网，并安装 curl、unzip。新建独立 Python 3.10 环境，安装脚本会在这个环境中应用五个 vLLM 0.6.3.post1 源码修改，并安装两个外部基线的依赖。首次运行以同一用户预取 NLTK 和 tiktoken 资源。原始软硬件配置见 [环境快照](course_run/environment.txt) 和报告第六节。

```bash
python3.10 -m venv .venv-gpu
source .venv-gpu/bin/activate
bash setup_gpu.sh
python fetch_draft.py
python course_run/task_selection/external_baselines/fetch.py rag
python course_run/task_selection/external_baselines/fetch.py lingua
export PREFILL_TARGET="$PWD/models/Qwen2.5-7B-Instruct"
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir "$PREFILL_TARGET"
mkdir -p longbench
curl -fL --retry 2 https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip -o longbench/data.zip
unzip -qo longbench/data.zip -d longbench
export LONGBENCH_DATA="$PWD/longbench/data"
```

**执行测量。** 将以下命令中的 0 换成空闲卡号。已有主模型、草稿模型和 LongBench 原文时可分别设置 `PREFILL_TARGET`、`PREFILL_DRAFT` 和 `LONGBENCH_DATA`。脚本核验主模型和九个数据文件的 SHA-256，重建输入，运行逐步解码冒烟测试、Qasper/HotpotQA 对照、任务筛选、留出集和两项外部基线，再完成 CPU 测量与报告审计。

```bash
CUDA_VISIBLE_DEVICES=0 bash reproduce_all.sh --full
```

单独检查优化路径可运行 `CUDA_VISIBLE_DEVICES=0 bash course_run/run.sh dp-fast --smoke`。输出在对应实验目录的 `results-*.jsonl`、汇总表和 `course_run/analysis/`。质量与等价性按实测输出计算，绝对耗时与硬件计数受机器和负载影响。

## H800 PCIe 独立环境复测

2026-12-11 在同一服务器的新建 Python 环境中，用一张 H800 PCIe 80 GB 重新运行了报告中的全部实验组，共得到 496 条正式请求记录。留出阶段因共享设备的可用显存变化中断一次，从受影响的方法重新运行后完成。新测量中，两版 DP 在五个任务的 72 对请求上均选中相同位置并生成相同 token。优化 DP 在 LCC 的 ES 为 70.06，在 MultiFieldQA-EN 的 F1 为 72.21。报告所载 H800 SXM 的对应原测值为 69.38 和 70.30。

[复测原始记录与汇总](rechecks/h800-pcie.tar.gz) 包含全部 26 份逐请求结果及本次有变化的派生数据。要复核 PCIe 结果，在另一个干净克隆的根目录执行以下命令，使用上文的 CPU 审计环境。归档解压会覆盖该副本的测量记录。

```bash
tar -xzf rechecks/h800-pcie.tar.gz
bash reproduce_all.sh --audit-only
```
