# 近作与可检验差异

核对日 2026-12-02。沿着基础算法追到动态停止和在线选择，从硬件搜索论文反查其工作负载与校准预算。另外核对作者实现、官方基准和 Pythia 修订。检索组合含 speculative decoding、calibration cost、amortization、break-even、adaptive draft length、hardware-aware、BanditSpec、SpecSearch。在下列已查材料中未识别出同时固定这对 Pythia、8 条新设备请求、文档留出、按完整校准费判定有限服务量回本的实验。此判断限于已核对材料。

|一手工作|重合的设计|作者已有结论或设置|本题可检验变量|
|---|---|---|---|
|Leviathan 等，ICML 2023|小模型顺序起草，大模型并行校验，补目标 token|抽样保持目标分布。T5-XXL 上报告加速|确定贪心、任意 k 策略的有限序列证明及真实浮点差分。一次设备调参费。 [论文](https://proceedings.mlr.press/v202/leviathan23a.html)|
|Mamou 等，DISCO。HF/Intel 实装|动态决定何时结束草稿|DISCO 在线索上学分类器，论文在四个数据集上相对最佳固定长度平均约快 10%。HF 公开简化的置信阈值方案，RTX 4090 上增益依模型和任务而变|用公开的“纳入当前 token 后按置信度停”规则作可调强基线，统一 k 上限和生成器。 [论文](https://proceedings.mlr.press/v262/mamou24a.html) · [官方基准](https://github.com/gante/huggingface-demos/tree/main/experiments/faster_generation) · [技术报告](https://huggingface.co/blog/dynamic_speculation_lookahead) · [停止规则源码](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/generation/stopping_criteria.py)|
|Huang 等，SpecDec++，COLM 2025|分步预测是否值得继续起草|训练接受预测头。Alpaca 的 Llama-2-Chat 7B/70B 对上相对其静态推测基线有 7.2% 提升|少样本实测提交量/时间作选择，记录本地测量成本。训练头未移植。 [论文](https://arxiv.org/abs/2405.19715v3) · [作者实现](https://github.com/Kaffaljidhmah2/SpecDec_pp)|
|Hou 等，BanditSpec，ICML 2025|依提交量和耗时学习配置|服务过程中探索候选配置并研究累计 regret，覆盖多种草稿方法|拆出部署前的八提示校准费用，测冻结查表策略在预定请求数的墙钟。 [论文](https://proceedings.mlr.press/v267/hou25h.html) · [作者实现](https://github.com/sail-sg/BanditSpec)|
|Fonal，跨模型族推测解码，2026|消费级设备上测量何时达到普通贪心吞吐|在 M2 Pro 的波兰语任务上估计达到基线所需的接受率，该阈值随 k 上升|新设备校准花费的秒数、回收这笔费用所需的请求数，以及长度分组。 [论文与表 7](https://arxiv.org/html/2604.16368v1) · [作者评估代码](https://github.com/krzysiekfonal/llm_drafter_research_bielik)|
|Yildirim 等，SpecSearch，2026-11-17 v1|设备计时、选择 k 或退回普通自回归|Qwen3-4B/DFlash、四种 GPU。穷举每 GPU 共 360 次运行，也研究用其他设备训练的部署预测器|同一 CPU、不同请求长度。测完整校准费与后续服务量之间的关系。同设备条件无法复现留一 GPU 外推。v1 正文及定向检索未定位作者代码链接。 [v1](https://arxiv.org/abs/2611.22296v1) · [实验与校准细节](https://arxiv.org/html/2611.22296v1)|

Pythia 作者提供不同训练轨迹与修订。本仓库锁定常规非去重 70M/410M 上传提交，独立检查实际分词器和输出空间。 [作者仓库](https://github.com/EleutherAI/pythia) · [70M](https://huggingface.co/EleutherAI/pythia-70m) · [410M](https://huggingface.co/EleutherAI/pythia-410m)

引用链也在论文正文中核对。BanditSpec 的方法部分从 Leviathan 与 Chen 的并行验证出发，附录 B 单独讨论 SpecDec++ 的训练头和可选配置范围。 [BanditSpec 正文及附录](https://arxiv.org/html/2505.15141v1) · [Chen 等的基础工作](https://arxiv.org/abs/2302.01318)
