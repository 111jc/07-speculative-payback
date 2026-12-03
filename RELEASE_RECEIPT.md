# 第 07 题发布回执

第 07 题通过终审。双语研究报告与同一代码树的复现包于 2026-12-03 公开。作者为梁家聪（Jiacong Liang）。

|项目|核验结果|
|---|---|
|GitHub|[111jc/07-speculative-payback](https://github.com/111jc/07-speculative-payback)|
|公开 Release|[v1.0.0](https://github.com/111jc/07-speculative-payback/releases/tag/v1.0.0)，2026-12-03 16:41:03，中国标准时间|
|标签与实际提交|v1.0.0，1989e358e14fea8e41ddea6d857cc664dfbdf54b|
|Zenodo 正式版本|[记录 24774438](https://zenodo.org/records/24774438)，Software，1.0.0，2026-12-03|
|本版本复现包 DOI|[10.5281/zenodo.24774438](https://doi.org/10.5281/zenodo.24774438)，DataCite 可查询，解析至该公开记录|
|署名与许可|Jiacong Liang。记录软件许可 MIT，报告及原作者自制图表 CC BY 4.0。范围见 [LICENSES.md](LICENSES.md)。|

## 回下载验证

从公开 GitHub Release 下载中英文 PDF、复现 ZIP 和 SHA256SUMS。四个资产与提交前的候选字节一致。Zenodo 由同一 Release 自动归档，版本页关联该 v1.0.0 标签。下载 Zenodo ZIP，逐一核对清单中的 113 个文件，并单独核对清单本身。中英文 PDF、两份 TeX 入口、共用文献库、图表、原始日志、Lean 源码、终审报告及复现入口均齐全。GitHub Release 说明已回填版本 DOI。

|文件|SHA-256|
|---|---|
|英文 PDF|385be74d90d0a59f058f1d8bad3bb66bd463c497dc8845978d07b811b032f10a|
|中文 PDF|a47609e5a18dacaf061aa7686893b674efe84d82dd867d57191b5893ba899fa4|
|归档内 SHA256SUMS|b0c22f5d30d36f8cc0d0791f76d0198be94adb9cc99e2d04e07f89802e92df19|
|GitHub 复现资产 ZIP|ce6e942872f7e2b08c12d732c4efbb94e58d75249de4c7bdc06f60dfabf0cfe4|
|Zenodo 自动归档 ZIP|dbaa58e201d5031f14b965b188655e155838885d9f175866cf535a3b5e2216a4|

解压任一版本包，在包根目录运行以下命令重算原结果并核对文件。

```sh
uv run --frozen python scripts/reproduce.py report
python scripts/verify_release.py
```

源版本包含完整 Lean 验证和主条件复跑。另对候选 ZIP 解压重编译，两份 PDF 在锁定的 Tectonic 构建环境中均复现为相同字节。参见 [终审](AUDIT.md) 和 [双语构建](paper/README.md)。
