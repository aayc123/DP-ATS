# DP-ATS

本项目研究单卡长上下文推理中的首 token 延迟与选块质量。实验在 Qwen2.5-7B-Instruct 和 NVIDIA H800 上进行。[研究报告 PDF](研究报告.pdf) · [Markdown 与原图](研究报告.md)

## 从逐请求记录复现结果

使用 Python 3.10，绘制中文图表时安装 Noto Sans CJK 字体。下列命令在仓库根目录执行，所需输入及测量记录已随仓库提供。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce_all.sh
```

脚本用 SymPy 对非负惩罚的两种前驱次序验证转移最优值相等，再从各方法的原始生成结果重算 F1、编辑相似度、保留率与 TTFT 分位数，核对五个任务中 72 对请求的位置哈希和输出 token，并生成四张图。运行会更新派生汇总和 PNG。原始推理与 CPU 性能计数的实测配置保存在 [环境快照](course_run/environment.txt) 和各实验目录的 config JSON 中。GPU 压缩组和原 CPU 求解器的性能数字使用已保存的测量记录。

| 内容 | 文件 |
|---|---|
| 逐请求输入、预测、CPU 求解时间与首 token 延迟 | [首轮记录](course_run/)、[任务筛选与留出](course_run/task_selection/) |
| 结果审计、计数器与形式化验证 | [分析目录](course_run/analysis/) |
| 独立符号验证与结果复算入口 | [reproduce_all.sh](reproduce_all.sh) |
| 完整输入基线的独立测量源码 | [measure_full.py](measure_full.py) |

## 重新测量完整输入基线

使用 Linux x86_64、Python 3.10、支持 CUDA 12.1 的 NVIDIA 驱动及一张空闲 H800 80 GB。创建单独环境并准备主模型，然后选择一组输入。模型 SHA-256 清单覆盖分片、配置和分词器。输出文件需要使用新路径。

```bash
python3.10 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -c course_run/environment.txt vllm==0.6.3.post1 transformers==4.50.2 huggingface_hub==0.36.2
export TARGET_MODEL="$PWD/models/Qwen2.5-7B-Instruct"
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir "$TARGET_MODEL"
manifest="$PWD/course_run/target.sha256"
(cd "$TARGET_MODEL" && sha256sum -c "$manifest")
CUDA_VISIBLE_DEVICES=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN python measure_full.py --model "$TARGET_MODEL" --split primary --output full-primary.jsonl
```

`primary` 先独立预热，再对 Qasper 和 HotpotQA 的正式题正反序各测一遍。`holdout` 运行 LCC 与 MultiFieldQA-ZH，`qa` 运行 MultiFieldQA-EN，后两组各测一遍。TTFT 从提交预分词输入之前计时，到引擎第一次返回生成 token 截止。环境和设备负载会影响实测数值。AI 辅助范围见报告第七节，复算和符号验证在本地运行。
