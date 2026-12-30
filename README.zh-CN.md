<h1 align="center">SCEL-HSI</h1>

<p align="center"><strong>找出复用的高光谱场景，逐像元检查类别标签。</strong></p>

<div align="center">

[English](README.md) · **简体中文** · [CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml) · [许可](LICENSE)

</div>

<p align="center"><img src="assets/banner.zh-CN.svg" alt="四波段合成立方体上标出类别从 1 变为 4 和从 1 变为 2 的位置。" width="960"></p>

**一分钟检查类别标注** · 两份 MAT 文件的 768 个前景位置完全重合，类别标注却可能不同。在仓库根目录用 Python 3.9+ 运行[合成示例](examples/verify_labels.py)。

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

<p align="center"><img src="assets/badges.zh-CN.svg" width="705" alt="SCEL-HSI 0.1.0 · Python · NumPy · SciPy · OpenCV · Ruff"></p>

[为什么需要 SCEL-HSI？](#为什么需要-scel-hsi) · [快速上手](#快速上手) · [解读结果](#解读结果) · [输入、输出与退出码](#输入输出与退出码) · [发布前验证](#发布前验证)

## 为什么需要 SCEL-HSI？

重命名会掩盖重复文件，类型转换会改变文件字节，相同场景也可能带有互相冲突的掩码。SCEL-HSI 先按数值完全一致的场景分组，再给出需要人工复核的裁剪或变换候选。

<p align="center">
  <img src="assets/concept.zh-CN.svg" width="960" alt="局部类别图第 2 行第 3 列和第 5 行第 7 列发生变化，前景位置保持一致。">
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

以下是合成示例的实际输出。

```text
Shape: (24, 32, 16)
uint16 digest:  836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
float64 digest: 836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
Exact numerical identity: True
```

<p align="center">
  <img src="assets/demo.zh-CN.svg" width="960" alt="四波段 MAT 样例有两处类别差异。另一对十六波段样例在类型转换后摘要不变。">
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

## 审计文件或目录

### 在本地生成四份输入

在仓库根目录运行一次下方 Python 代码。它会新建 `example-scenes` 目录，若已存在则停止。四份文件的立方体数值相同，只有两份 MAT 含类别图。第二张图中，一个前景像元改成背景，另一个像元改为其他前景类别。

```python
from pathlib import Path
import numpy as np
from scipy.io import savemat

root = Path("example-scenes")
root.mkdir()
cube = np.arange(24 * 32 * 16, dtype=np.uint16).reshape(24, 32, 16)
gt = np.ones((24, 32), dtype=np.uint8)
savemat(root / "left.mat", {"data": cube, "gt": gt})
gt[0, 1], gt[2, 3] = 0, 4
savemat(root / "right.mat", {"data": cube.astype(np.float64), "gt": gt})
np.save(root / "a.npy", cube)
np.save(root / "b.npy", cube.astype(np.float64))
```

### 核验掩码、检查所有文件对并比较摘要

```bash
scel-hsi audit example-scenes/left.mat example-scenes/right.mat --check-masks
scel-hsi audit example-scenes --check-masks -t 0.75 -o example-scenes/pairs.csv
scel-hsi audit example-scenes/a.npy example-scenes/b.npy --all
```

第一条命令在耗时汇总前给出以下结果。

```text
[SAME_CUBE_DIFF_MASK] scel=1.000 overlap=1.00 spectral=1.000 mask=diff:1 | left.mat <-> right.mat
```

扫描整个目录时，全部六对结果写入 `example-scenes` 下的 `pairs.csv`。汇总中可见 `exact=5, diff_mask=1, candidate=0`，因为只有两个 MAT 文件都带有掩码。NPY 示例加上了 `--all`，即使存在未关联的文件对也会显示。请为 CSV 指定新路径，`-o` 可覆盖已有报告。

```bash
scel-hsi hash example-scenes/left.mat example-scenes/right.mat
```

两行都以 `64d9afc5187b02f183efef1c161cc831205d7d40216ff59bfad20a442bad6749` 开头。摘要只覆盖立方体的形状和数值，标注变化不影响摘要。

## 比较两份标注

```bash
scel-hsi labels example-scenes/left.mat example-scenes/right.mat --key data --label-key gt
```

预期退出 `1`。JSON 给出 `different_pixels=2` 和 `support_differences=1`。请单独运行下方审计命令，导出类别比较结果。

```bash
scel-hsi audit example-scenes/left.mat example-scenes/right.mat --check-labels -o example-scenes/classes.csv
```

CSV 中包含 `mask_status=labels:diff:2` 和 JSON 格式的 `label_details` 单元格。此处只传两个 MAT 文件，因为 NPY 输入没有类别图。

单对文件可用 `labels` 作为门禁，也适合小图或无纹理场景。立方体摘要不同时退出 `2`，不对标注是否匹配下结论。常规 `audit` 仍有配准要求，成功写出发现后退出 `0`。同一立方体的类别冲突会标记为 `same_cube_diff_mask` 和 `mask_status=labels:diff:N`。原有 `--check-masks` 只比较大于零的像元范围，与类别模式互斥。

- 两条命令都可指定 `--label-key`，自动启用类别模式。默认要求每个 MAT 中 `map`、`gt`、`groundtruth`、`mask`、`label` 恰好有一个二维变量。
- 类别图须与立方体网格相同，类别编号必须是有符号 64 位范围内的有限整数。零和负值也参与比较。不会自动重映射类别、重采样或忽略特定编号。
- Python 可调用 `compare_label_files(left, right, label_key="gt")`、`audit_paths(files, check_labels=True)`。仅当数组已对齐时直接用 `compare_labels(a, b)`。`bounds` 格式为 `[row_start, col_start, row_stop, col_stop]`，起始行列计入范围，结束行列不计入。类别图相同时，包围框和首处差异均为 `null`。

## Python 接口

沿用上面的文件。`compare` 返回证据分数及仿射变换，若没有符合条件的变换，后者可为 `None`。`audit_paths` 还会检查精确一致性，并按要求比较掩码。

```python
from scel_hsi import audit_paths, compare, compare_label_files, cube_digest, load_cube, prepare

files = ["example-scenes/left.mat", "example-scenes/right.mat"]
a, b = map(load_cube, files)
print("Equal digests:", cube_digest(a) == cube_digest(b))
metrics, affine_matrix = compare(prepare(a), prepare(b))
print(f"SCEL score: {metrics['scel']:.3f}")
row = audit_paths(files, threshold=0.75, check_masks=True)[0]
print(row["decision"], row["mask_status"])
labels = compare_label_files(*files, label_key="gt")
print("Changed labels:", labels["different_pixels"], labels["bounds"])
```

```text
Equal digests: True
SCEL score: 1.000
same_cube_diff_mask diff:1
Changed labels: 2 [0, 1, 3, 4]
```

## 工作机制

SCEL-HSI 按摘要聚合相同的立方体。比较不同组时，结合双视图 SIFT 与 RANSAC 几何配准、局部细节和线性光谱中心核对齐（CKA）。比较次数随不同组的数量呈二次增长。

支持 H × W × B 三维 `.npy` / `.mat` 以及以数字结尾的 PNG 波段目录。PNG 按数值编号排序，拒绝重复编号。MAT 变量不明确时用 `--key VARIABLE` 指定。`--check-masks` 比较常见 MAT 掩码字段的正像元区域。CSV 记录路径、摘要、判定、变换及证据分数。

## 边界与排查

- `audit` 与 `prepare` 要求立方体内数值有限、宽高均不少于 24 像元，且至少有三个波段，采样波段中至少两个需要有数值变化。小图或无纹理场景可用 `hash` 或 `labels`。不支持复数数组和超过 64 位的浮点类型。
- 不支持镜像反转。纹理过少或重叠区域小于较小图幅的约三分之一时，配准可能失败。排除候选场景前，请复核来源记录。适用规模为数十至数百个场景。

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
