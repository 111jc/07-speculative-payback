# 第 07 题终审报告

审查日期 2026-12-03。署名梁家聪（Jiacong Liang）。本报告审查 `8f6aacb` 的实机证据、干净环境复跑、双语终稿和公开文件。预注册与冻结执行器分别记于 `51b0311` 和 `1b1bf5e`。原计划允许 8 或 32 条校准提示，本稿两次均用 8 条。[原实验约定](PREREGISTRATION.md) · [历史初稿](PAPER.md)

## 主张与证据

|主张|对照、假设或统计单位|原始证据与复现入口|复核与修订|
|---|---|---|---|
|1. 校准在实测网格内未回本|收缩减纯目标累计总墙钟，包含各自一次费用。网格 8、16、24、32 条。|[原墙钟块](runs/ryzen8845hs/blocks.jsonl) · [原费用](runs/ryzen8845hs/costs.json) · [独立重算](audit/original-summary.json) · [主曲线](results/curve.csv)|通过。32 条为 594.2481545 对 141.806202 秒，差 +452.4419525 秒，以纯目标总量为分母得 +319.06%。同时区间 [+431.26,+472.66] 秒。四个网格区间均大于零，也未达到 5% 的最小有意义节省。|
|2. 服务节省 30.68 秒|同 32 篇文档的活动窗。模型已驻留、输入已分词。|[逐请求纳秒](runs/ryzen8845hs/service.jsonl) · [配对服务对照](results/service_contrasts.csv) · [吞吐与延迟](results/steady.csv)|通过。108.60 对 139.28 秒，差的点态区间 [-47.19,-14.80]。吞吐 4.71 对 3.68 token/s，p95 6.33 对 7.53 秒。p95 为样本线性分位数，作为描述。|
|3. 一次费用 485.65 秒|本地搜索逐个候选预热，8×5 次回放，拟合另计单调时间。已选定策略及贪心各一次预热。|[逐次预热](runs/ryzen8845hs/warm.jsonl) · [搜索窗口](runs/ryzen8845hs/profile_wall.jsonl) · [账本](runs/ryzen8845hs/costs.json)|通过。54.4508901 秒预热，431.1990896 秒搜索，0.0000958 秒拟合。纯目标预热 2.5247528 秒。两版明确计时边界及负载快照口径。|
|4. 收缩消融|同一批提示、同 40 次测量，各收完整搜索费。按初始输入长度选 k。|[校准明细](runs/ryzen8845hs/profile.jsonl) · [策略](runs/ryzen8845hs/policies.json) · [拟合](scripts/policy.py)|通过并收窄。原实验两表均选 1/4，差 -0.94 秒，点态区间 [-17.17,+16.57]。复跑普通表 0/2、收缩 0/1，收缩减普通 -12.23 秒，点态区间 [-19.44,-6.56]。前者同动作复测，后者只支持第二时段这次选表。|
|5. 固定长度与置信度公平|同一生成器、模型、测试顺序、最大 k 和质量门槛。复用配置和在本机取得配置的费用分别计算。|[候选回放](runs/ryzen8845hs/profile.jsonl) · [费用敏感性](results/local_dev_costs.csv) · [HF 停止规则](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/generation/stopping_criteria.py)|通过。开发各试 5 个候选，固定可退回 k=0。开发及本地阈值各在相应的相同 8 条提示上评估 40 次。复用开发阈值 0.3 总计 101.51 秒，本机支付开发费为 939.26 秒。开发固定对应 130.84、718.80 秒。两个 k=0 流的服务差为 -11.45 秒，区间跨零，提供同动作复测参照。|
|6. 长度、缓存及负载|边际长度每组 16 篇，输入×输出每组 8 篇。缓存与负载对照用同样前八篇、沿用策略，只比较服务。|[边际长度](results/by_length.csv) · [联合长度](results/by_shape.csv) · [服务差](results/matched_sensitivity.csv)|通过并收窄。各终点计全额费用均未回本。开 KV、关 KV、额外两工作进程的服务差依次 -10.98、-22.50、-0.07 秒。额外进程的区间跨零，自然负载随时段变化。|
|7. 分组与测试泄漏|每本书／每个教程文件只提供一个提示。8 开发、8 校准、32 测试、24 预留扩展。|[不可变清单](data/split.jsonl) · [重建检查](audit/repeat-summary.json) · [数据准备](scripts/prepare_data.py)|通过。72 个文档标识、原文件散列及输入散列各自唯一。重建样本的跨组完全相同 16-token 窗口为零。开发及校准候选的独立拟合重查未使用测试。公开文本的模型预训练暴露未知。|
|8. 统计与量纲|按领域配对抽文档 20,000 次，固定校准费及策略。四个主点尾概率 0.05/(2×4)。|[独立审计](scripts/audit_study.py) · [绘图制表](scripts/analyze.py) · [整块区间](results/block_sensitivity.csv)|通过。纳秒只除 10^9 一次。四条请求之和等于活动窗。主点同时区间，其余点态。整块重采样在 32 条得 [+431.55,+469.96] 秒。区间条件于各次运行，跨时段和重新校准的变异未纳入。|
|9. FP32 词元与终止一致|映射、特殊 ID、并列最低 ID，比较独立 HF 目标生成。|[词元检查](runs/ryzen8845hs/tokenizer.json) · [逐请求差分](runs/ryzen8845hs/checks.jsonl) · [受控终止](evidence/forced_stop.jsonl)|通过。50,277 映射，50,304 输出列，BOS/EOS/UNK=0，PAD 未设。48,600 个一轮检查、4,860 个完整检查。原运行 216 个事前对照和 336 个计时请求零分歧。主要条件均到上限，另跑 18 个真实权重受控 EOS 用例。|
|10. 浮点路径的边界|同 64 个目标前缀，带 KV 的逐步与关 KV 的整块。|[分歧清单](evidence/precision_disagreements.csv) · [位置级记录](evidence/precision_positions.jsonl)|通过并保留反例。FP32 零处、BF16 一处路径分歧，输入输出教程第 8 个位置，ID 89 对 1344，最大值各自唯一。逐步 FP32 与 BF16 有七处不同。|
|11. Lean 前缀与完整等价|词元相等可判定，固定 EOS，有限预算，完整历史上的同一确定目标函数，草稿可逐轮任意有限。|[定理源码](lean/Payback.lean) · [假设与边界](PROOF.md) · [新构建日志](audit/lean-verification.txt)|通过。Lean 4.19.0 / Std。新检出运行 lake build、lake env lean Payback.lean。三个定理均仅依赖 propext。扫描无 sorry、admit、自设未证公理、unsafe、native_decide。张量与浮点实现另作实机检查。|
|12. 干净环境复跑主条件|锁定依赖新环境，重新核验输入和权重。七策略、同一物理 CPU 和同样 32 篇，开 KV。|[复跑全量原始日志](audit/primary-rerun) · [复跑重算](audit/repeat-summary.json)|通过。224 次计时零分歧。费用 391.45 秒，总耗时 447.33 对 81.11 秒，差 +366.22 秒，同时区间 [+356.08,+375.30]。四点均未回本。额外负载和关闭缓存沿用原对照记录。|
|13. 创新与引用|逐篇核对基础算法、自适应草稿、硬件搜索及付费适应的先例。|[对照与作者代码](RELATED_WORK.md) · [共用文献库](paper/references.bib)|通过并收窄。补入 Chordiya 的消费级后端实测及 Liang、Wen、Yang 的在线训练回报。贡献是冻结权重的小预算本地搜索与有限服务量的实测。PG-19 采用含 Chloe Hillier 的最终 ICLR 署名，Fonał 引用 v2。|
|14. 署名、授权与版本|确认姓名梁家聪。他提出题目和执行要求并授权发布。写作、实现、证明、运行、分析与终审披露 AI 参与。|[CITATION](CITATION.cff) · [Zenodo 元数据](.zenodo.json) · [许可范围](LICENSES.md) · [外部数据与模型条款](DATA_AND_LICENSES.md)|通过。单位与 ORCID 无已确认条目。代码与 Lean 为 MIT，稿件及自制图表为 CC BY 4.0。模型、语料正文与本机缓存按获取脚本另取。版本按研究报告／软件复现包发布。|

## 重跑与逐页核验

干净复跑从已有提交克隆。先用 `uv sync --frozen` 建立全新的依赖环境，再按锁文件核验 10 个模型文件和 72 个源文件，重新构造所有提示。复跑配置与冻结配置仅在 `sensitivity=[]` 不同。公开读者可用以下命令回查并把新摘要保存到独立目录。

```sh
uv run --frozen python scripts/reproduce.py report
uv run --frozen python scripts/audit_study.py runs/ryzen8845hs .tmp/audit-original.json
uv run --frozen python scripts/audit_study.py audit/primary-rerun .tmp/audit-repeat.json
uv run --frozen python scripts/reproduce.py check
python scripts/verify_release.py
```

加 `--requests .private/requests.jsonl` 可复核本机重建的输入窗口。干净环境的三项边界测试及 53,460 个枚举通过。真实权重精度审计重复得到同一分歧位置、同一组 token ID，且 18 个强制停止均通过。[功能复核记录](audit/clean-checks.txt) · [精度复跑摘要](audit/precision-rerun.json)

两稿共享公式、表数据、绘图数据、文献顺序和编号。复核双语摘要、定理条件、正负号及取整位数。TeX 使用 IEEEtran conference 双栏、IEEEtran 文献样式，中文用 Fandol。构建日志检查公式和引用，另渲染所有页检查版面、溢出、字体及图表。[版面记录](audit/pdf-verification.txt) · [源码与构建入口](paper/README.md)
