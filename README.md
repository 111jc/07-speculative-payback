# 07 · 把设备校准成本计入投机解码收益

本仓库研究一台已加载 Pythia-70M 草稿模型和 Pythia-410M 目标模型的 CPU，在只有 8 条校准请求时，按输入长度选草稿长度需要多少后续请求才能回本。32 篇独立留出文档来自 PG-19 和 CPython 英文教程。主表把一次预热、本机调参以及真实处理 8/16/24/32 条请求的墙钟相加。

[中文 PDF](paper/paper-zh.pdf) · [English PDF](paper/paper-en.pdf) · [IEEEtran 源码与编译](paper/README.md) · [终审报告](AUDIT.md) · [预注册](PREREGISTRATION.md) · [Lean 定理](PROOF.md)

**这台 CPU 在 8、16、24、32 条请求处均未回本。** 完成 32 条请求时，含一次费用的收缩表为 594.25 秒，纯目标贪心为 141.81 秒，差 +452.44 秒（配对文档、四点同时 95% 区间 +431.26 至 +472.66 秒）。收缩表的纯服务时间为 108.60 秒，低于纯目标的 139.28 秒。它为 8 条提示的 40 次回放、预热和拟合支付了 485.65 秒。普通表和收缩表均为短、长输入选出 k=1、4。[主曲线原始数值](results/curve.csv) · [费用分解](results/costs.csv)

三种条件共 336 次 FP32 计时请求，与纯目标输出逐 token 及终止原因一致。另测的 64 个真实前缀位置中，BF16 的逐步和块状前向有一处给出不同的 argmax，两者各自的最大值均唯一。[实际数值分歧](evidence/precision_disagreements.csv)

干净环境在同一 CPU、同 32 篇文档上重校准并复跑七种主要策略。收缩表总时间 **447.33 秒**，纯目标 **81.11 秒**，差 +366.22 秒（同时 95% 区间 +356.08 至 +375.30 秒）。224 次复跑计时请求全部通过逐词元和终止原因检查。[复跑摘要](audit/repeat-summary.json) · [原始复跑日志](audit/primary-rerun)

## 最小复现

在仓库根目录执行下列一条命令。它使用 uv 和 Python 3.13，从随仓库发布的原始日志重算所有统计表和两幅图，无需下载模型。精确解释器版本和依赖分别见 .python-version 与 uv.lock。

```sh
uv run --frozen python scripts/reproduce.py report
```

[核心对照](results/core.csv) · [主指标曲线](results/curve.csv) · [长度分组](results/by_length.csv) · [吞吐与 p95](results/steady.csv) · [逐候选校准统计](results/calibration_estimates.csv) · [一次成本](results/costs.csv)

终稿从这些表格和复跑摘要生成共用的数值宏。两版各自的编译方式、字体和引用在[论文目录](paper/README.md)中记录。

## 在另一台机器重做计时

下列命令各自从固定上游获取缺失的权重和文档，检查 SHA-256、生成相同提示、执行差分门槛，随后做校准、计时和精度审计。生成出的报告和原始记录在新目录中。目录已存在时脚本会要求换名，以便保留历次结果。

```sh
uv run --frozen python scripts/reproduce.py run --out runs/local-replication
uv run --frozen python scripts/reproduce.py run --cal 32 --out runs/local-cal32
```

本机使用 Windows x64、四个 PyTorch 算子线程、一个 inter-op 线程、eager FP32、batch=1。预装 CUDA 后端且能运行锁定依赖的机器可加 `--device cuda`。CUDA 的计时在边界同步。施压变体的两个工作进程始终占用 CPU，因此 CUDA 复跑时它代表主机侧负载。模型、原始语料和环境各存于被 Git 忽略的目录。源文档仅需首次下载，后续重跑先比对固定清单。每个规模独立拟合设备策略。

另备有 [长服务量协议](protocols/volume512.md)。执行时逐条服务 512 次，按 32 个独立文档聚类。当前已核验运行清单；本稿的实际服务量上界为 32 条。长协议需先在同一物理设备产生完整基础运行，并保持相同后端及线程设置。

```sh
python scripts/volume.py --plan-only
uv run --frozen python scripts/volume.py --source runs/local-replication --out runs/local-volume512
```

## 正确性和证据

安装 elan 并允许其提供 lean/lean-toolchain 指定的 Lean 4.19.0 后，运行以下命令可重做小词表穷举、Lake 构建和公理审计。Lean 部分使用工具链自带 Std。

```sh
uv run --frozen python scripts/reproduce.py check
```

- 本地 Git 的预注册提交为 `51b0311`。输入与计时代码冻结在 `1b1bf5e`。文档准备阶段的一处源文件替换记在 [运行记录](AMENDMENTS.md)。
- [模型锁](data/models.lock.json) 与 [文档清单](data/split.jsonl) 记录修订、文件和提示散列、分配与长度。[设备记录](evidence/hardware.json) 与 [运行环境](runs/ryzen8845hs/environment.json) 记录物理设备、后端和实验代码散列。
- [原始运行](runs/ryzen8845hs) 可按 doc、condition、method、block 回查到逐请求与逐轮证据。[日志字段](LOG_FORMAT.md) 给出每项单位和计时边界。
- [定理源码](lean/Payback.lean)、[Lake 日志](evidence/lake-build.txt)、[公理清单](evidence/axioms.txt)、[真实后端精度审计](evidence/precision_summary.json) 分别覆盖抽象语义与浮点行为。
- 运行 `python scripts/verify_release.py` 可校验交付文件及主运行指纹。新跑的复现实验请放在 runs/local-* 中。代码及 Lean 采用 MIT，双语报告及自制图表采用 CC BY 4.0。引用请注明本版，署名梁家聪（Jiacong Liang）。[许可范围](LICENSES.md) · [上游许可](DATA_AND_LICENSES.md) · [引用格式](CITATION.cff)
