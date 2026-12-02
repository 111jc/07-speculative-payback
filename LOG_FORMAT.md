# 证据字段

每个时间戳单位在字段名注明。墙钟由单调的 perf_counter_ns 产生，utc 仅标记外部时间。计时块的首尾边界与其中请求的 ns 之和完全相等，制表前检查该等式以及方法次序、文档清单和每轮提交计数。

|文件|一行或一个对象的含义|
|---|---|
|data/models.lock.json、data/split.jsonl|Hub 提交与哈希、GCS 对象世代或 CPython 提交、原字节哈希、标准化换行后字符偏移、输入 ID 的 SHA-256、划分/领域/上下文/上限。输入散列是无空格 JSON 整数数组的 UTF-8 字节散列。|
|runs/ryzen8845hs/environment.json、config.json|实际后端、依赖、物理/逻辑资源、源文件哈希、数据划分与预注册约定哈希。启动时间使用 UTC。|
|small.json、synthetic.jsonl、tokenizer.json|有限枚举、人工精度反例、真实模型合成提示回归、词表映射/特殊 ID/输出头审计。|
|profile.jsonl、profile_wall.jsonl、warm.jsonl|一条请求和一个候选的计时。每个完整 40 候选回放的墙钟，含每种部署预热。phase 区分开发/校准与固定 k/置信度。候选表的 rounds 是 [提议数, 接受草稿数, 实际提交数, 轮内纳秒]。整次请求还含轮外开销。校准选择以整条请求墙钟为分母。|
|policies.json、costs.json|候选各档轮数、实际提交、计时与收缩分数。每种策略分别支付的预热/搜索/拟合纳秒，另记开发集搜索。|
|checks.jsonl|同一文档、条件、实际动作的计时前独立 HF 贪心序列。methods 包含共享完全相同 k/阈值的各策略。不同方法的服务计时始终独立。|
|service.jsonl、blocks.jsonl|每次部署策略在一条请求上的本轮日志、token 和结束原因。对应四条连续请求的实际墙钟与轮换位置、系统负载快照。|
|status.json|测量流程是否完整。存在输出分歧的流由结果中的 eligible 字段标记。|
|evidence/precision_positions.jsonl|同一真实模型、同一金标前缀的 FP32 / BF16，各自的顺序与块状 forward，记录 top-2、精确并列数和最大 logit 差。|
|results/*.csv、summary.json|从原始文件重算的成本、候选分数、主表、不同服务量与长度的区间、吞吐和 p95。delta 的方向见各表 baseline/method 及论文表头。|

profile 的 ms_per_round 用整次请求的墙钟除以总轮数分摊轮外费用。轮内计时用于审计，不能与同一请求的墙钟重复相加。在 CUDA 模式，主墙钟在边界同步。内部逐轮时钟包含 argmax 回传等隐式同步。主研究实际使用 CPU。
