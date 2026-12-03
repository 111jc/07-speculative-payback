# 许可和可分发材料

|材料|许可依据|仓库处理|
|---|---|---|
|本研究新写的 Python、Lean 和复现工具|MIT|可随仓库发布。 [许可](LICENSE)|
|本研究的中英文稿件、原创图和结果表|CC BY 4.0|署名梁家聪。版本化源文件与 PDF 置于 paper 目录。 [许可范围](LICENSES.md)|
|EleutherAI Pythia 的权重和分词器|两份官方模型卡均标 Apache-2.0|脚本从固定 Hub 提交获取，逐个文件校验 SHA-256。本仓库仅跟踪来源与散列。 [70M](https://huggingface.co/EleutherAI/pythia-70m) · [410M](https://huggingface.co/EleutherAI/pythia-410m)|
|DeepMind PG-19 的基准工程及数据集说明|发布页列 Apache-2.0。英文书籍源自 Project Gutenberg，原书的版权期限及使用条件随作品和所在地而异|按 GCS 对象 generation 拉取，记录文件与最终输入的散列。书籍原文与输入 token 仅存于本地忽略目录。 [PG-19](https://github.com/google-deepmind/pg19) · [Gutenberg 使用条款](https://www.gutenberg.org/policy/license.html)|
|CPython 3.13.2 英文 Tutorial 及 HOWTO|Python 文档适用 PSF 授权体系，文档中的示例代码另可使用 0BSD。个别材料保留原有署名和条款|固定 CPython 源提交按需拉取，每篇仅取一个连续窗口。不随仓库打包原文。 [固定源码](https://github.com/python/cpython/tree/4f8bb3947cfbc20f970ff9d9531e1132a9e95396/Doc) · [Python 许可](https://docs.python.org/3.13/license.html)|
|PyTorch、Transformers、Lean 和其余运行依赖|各自的上游许可|锁文件和工具链声明记录版本。安装目录、模型和工具链二进制均在忽略范围。|

研究日志保留模型输出的短 token ID 序列（每条至多为登记上限）、文档标识、校验散列与计时，供逐位置复核。未分发原始提示文本、私有用户请求或整部作品。
