<div align="center">

<img src="assets/banner.zh-CN.svg" width="960" alt="SCEL-HSI · 识别跨文件格式重复出现的场景。">

**划分数据集前，排查重复的高光谱立方体及标注冲突。**

<img src="assets/badges.zh-CN.svg" height="22" alt="SCEL-HSI 0.1.0 · Python · NumPy · SciPy · OpenCV · Ruff">

[English](README.md) · **简体中文** · [CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml) · [许可](LICENSE)

[为什么需要 SCEL-HSI？](#为什么需要-scel-hsi) · [快速上手](#快速上手) · [解读结果](#解读结果) · [输入、输出与退出码](#输入输出与退出码) · [发布前验证](#发布前验证)

</div>

**一分钟检查类别标注** · 两份 MAT 文件的前景位置完全相同，类别却可能不同。在仓库根目录用 Python 3.9+ 运行[合成示例](examples/verify_labels.py)。

```bash
python -m pip install .
python examples/verify_labels.py
```

```text
Positive support differences: 0
Class differences: 2
First change: row=2 col=3 left=1 right=4
Bounds: [2, 3, 6, 8]
```

只有立方体摘要相同才逐像元比较。坐标从 0 开始，包围框覆盖第 2–5 行、第 3–7 列。将差异判为标注错误前，请先确认两份数据的类别字典一致。

## 为什么需要 SCEL-HSI？

重命名会掩盖重复文件，类型转换会改变文件字节，相同场景也可能带有互相冲突的掩码。SCEL-HSI 先按数值完全一致的场景分组，再给出需要人工复核的裁剪或变换候选。

<p align="center">
  <img src="assets/concept.zh-CN.svg" width="960" alt="仅改变存储类型，场景数值仍可能完全一致">
</p>

## 快速上手

Python 3.9+，依赖 NumPy、SciPy、OpenCV（headless）。建议在虚拟环境执行。
```bash
git clone https://github.com/llwwx/SCEL-HSI.git
cd SCEL-HSI
python -m pip install .
```

运行[自带合成示例](examples/verify_identity.py)，无需下载数据：

```bash
python examples/verify_identity.py
```

实际输出：
```text
Shape: (24, 32, 16)
uint16 digest:  836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
float64 digest: 836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
Exact numerical identity: True
```

<p align="center">
  <img src="assets/demo.zh-CN.svg" width="960" alt="精确一致性 · 合成数据">
</p>

## 解读结果

示例中的小整数可无损转换为 float64。改变波段顺序或像元数值后，输入就已变化。对 `candidate` 关系，请结合原始场景和采集记录复核，再决定如何划分。

```python
import numpy as np
from scel_hsi import cube_digest

cube = np.arange(24 * 32 * 16, dtype=np.uint16).reshape(24, 32, 16)
assert cube_digest(cube) == cube_digest(cube.astype(np.float64))
assert cube_digest(cube) != cube_digest(cube[:, :, ::-1])
```

安装后可将这条命令加入 CI，检查示例是否通过。

```bash
python examples/verify_identity.py
```

## 输入、输出与退出码

| 项目 | 约束 |
| --- | --- |
| `hash` / `audit` | 实数三维数组按高 × 宽 × 波段排列。可用 `--key` 指定 MAT 变量。 |
| `--threshold` | 候选关系的分数阈值须在 [0, 1] 内且有限，默认 0.75。 |
| `labels LEFT.mat RIGHT.mat` | 要求立方体完全相同，输出 JSON 类别比较结果、首处差异和包围框。 |
| `audit --check-labels` | 每个输入必须有类别图。CSV 增加 `label_details` 列，只有完全相同的立方体对写入 JSON。 |
| `--check-masks` | 数值相同的两个 MAT 场景均有掩码时，比较正像元位置。 |
| `-o report.csv` | 每对场景一行。`not_linked` 不能证明两个场景相互独立。 |

`0` 完成检查，`audit` 有发现也返回 0 · `1` `labels` 检出类别不一致、未找到可用输入或数量不足 · `2` 参数或文件读取错误。自动审核数据划分时请读取 CSV 中的 decision 列。

[掩码回归测试](tests/test_properties.py) 的 Python 记录节选，以下用 JSON 展示。命令行写出 CSV。

```json
{"decision":"same_cube_diff_mask","mask_status":"diff:25","scel":1.0}
```

## 比较两份标注

```bash
scel-hsi labels left.mat right.mat --key data --label-key gt
scel-hsi audit left.mat right.mat --check-labels -o pairs.csv
```

单对文件可用 `labels` 作为门禁，也适合小图或无纹理场景。立方体摘要不同时退出 `2`，不对标注是否匹配下结论。常规 `audit` 仍有配准要求，成功写出发现后退出 `0`。同一立方体的类别冲突会标记为 `same_cube_diff_mask` 和 `mask_status=labels:diff:N`。原有 `--check-masks` 只比较大于零的像元范围，与类别模式互斥。

- 两条命令都可指定 `--label-key`，自动启用类别模式。默认要求每个 MAT 中 `map`、`gt`、`groundtruth`、`mask`、`label` 恰好有一个二维变量。
- 类别图须与立方体网格相同，类别编号必须是有符号 64 位范围内的有限整数。零和负值也参与比较。不会自动重映射类别、重采样或忽略特定编号。
- Python 可调用 `compare_label_files(left, right, label_key="gt")`、`audit_paths(files, check_labels=True)`。仅当数组已对齐时直接用 `compare_labels(a, b)`。`bounds` 依次为起始行、起始列、结束行、结束列，两个结束位置均不含。类别图相同时，包围框和首处差异均为 null。

## 审计真实数据

```bash
scel-hsi hash ./Stone.mat ./Cri.mat
scel-hsi audit ./datasets/hsi/ --check-masks -t 0.75 -o audit_report.csv
scel-hsi audit ./a.npy ./b.npy --all
```

支持 H × W × B 三维 `.npy` / `.mat` 以及以数字结尾的 PNG 波段目录。PNG 按数值编号排序，拒绝重复编号。MAT 变量不明确时用 `--key VARIABLE` 指定；`--check-masks` 比较常见 MAT 二维掩膜的正像元区域。CSV 记录路径、哈希、判定、变换及证据分数。

## 工作机制

数值摘要先聚合完全一致的立方体；使用双视图 SIFT + RANSAC 估计几何配准，结合线性光谱中心核对齐（CKA）及局部细节评估候选副本。不同立方体组的两两比较成本仍为二次增长。

## Python 接口

```python
from scel_hsi import audit_paths, cube_digest, load_cube

a = load_cube("Cri.mat")
b = load_cube("Stone.mat")
print(cube_digest(a) == cube_digest(b))
rows = audit_paths(["Cri.mat", "Stone.mat"], threshold=0.75, check_masks=True)
print(rows[0]["decision"])
```

## 边界与排查

不匹配镜像反转；小于较小图幅约 1/3 的重叠或无纹理区域可能导致配准失败。适用于数十至数百个场景，复杂或超双精度浮点类型将拒绝而非静默丢失精度。候选关系须结合来源证明核实；几何证据不足时，可以单独计算哈希。

## 贡献

反馈问题时附最小合成数据对与实际/预期结果，避免上传未公开影像。执行 `python -m pip install ".[dev]"`、`python -m pytest tests/ -v` 验证。

[提交问题](https://github.com/llwwx/SCEL-HSI/issues) · [MIT 许可证](LICENSE)

## 发布前验证

在独立环境中，从干净的仓库根目录运行。完整平台组合见 [CI 配置](.github/workflows/ci.yml)。

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## 开源许可

[MIT](LICENSE)
