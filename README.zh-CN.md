# SCEL-HSI · 高光谱数据集去重与来源审计

**在训练前识别重复影像、变换副本与标签不一致问题。**

[![CI](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/SCEL-HSI/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-CPU-0A7E8C)](pyproject.toml)

[English](README.md) · **简体中文**

SCEL-HSI 是无需训练的只读数据审计工具。即使文件名或数值类型不同，也能识别完全一致的立方体、同一影像的二值异常掩膜冲突，以及可能由裁剪、旋转、重采样等产生的副本。无需 GPU 或模型权重。

| 判定 | 解释与建议 |
|---|---|
| `exact_identity` | 数值摘要一致；相关样本宜进入同一数据划分 |
| `same_cube_diff_mask` | 影像一致但二值异常掩膜不同，需核查标注来源 |
| `candidate` | 几何配准和光谱相似性支持候选变换关系 |
| `not_linked` | 当前证据未建立关联，不代表证明数据独立 |

## 安装并运行

Python 3.9+，依赖 NumPy、SciPy、OpenCV（headless）。建议在虚拟环境执行。
~~~bash
git clone https://github.com/llwwx/SCEL-HSI.git
cd SCEL-HSI
python -m pip install .
~~~

运行[自带合成示例](examples/verify_identity.py)，无需下载数据：

~~~bash
python examples/verify_identity.py
~~~

实际输出：
~~~text
Shape: (24, 32, 16)
uint16 digest:  836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
float64 digest: 836f3ad135b0cf05061af068dff271460251d18872a93bed0668c2f97be498af
Exact numerical identity: True
~~~

## 审计真实数据

~~~bash
scel-hsi hash ./Stone.mat ./Cri.mat
scel-hsi audit ./datasets/hsi/ --check-masks -t 0.75 -o audit_report.csv
scel-hsi audit ./a.npy ./b.npy --all
~~~

支持 H × W × B 三维 `.npy` / `.mat` 以及以数字结尾的 PNG 波段目录。PNG 按数值编号排序，拒绝重复编号。MAT 变量不明确时用 `--key VARIABLE` 指定；`--check-masks` 比较常见 MAT 二维掩膜的正像元区域。CSV 记录路径、哈希、判定、变换及证据分数。

## 工作机制

数值摘要先聚合完全一致的立方体；使用双视图 SIFT + RANSAC 估计几何配准，结合线性光谱中心核对齐（CKA）及局部细节评估候选副本。不同立方体组的两两比较成本仍为二次增长。

## Python 接口

~~~python
from scel_hsi import audit_paths, cube_digest, load_cube

a = load_cube("Cri.mat")
b = load_cube("Stone.mat")
print(cube_digest(a) == cube_digest(b))
rows = audit_paths(["Cri.mat", "Stone.mat"], threshold=0.75, check_masks=True)
print(rows[0]["decision"])
~~~

## 边界与排查

不匹配镜像反转；小于较小图幅约 1/3 的重叠或无纹理区域可能导致配准失败。适用于数十至数百个场景，复杂或超双精度浮点类型将拒绝而非静默丢失精度。候选关系须结合来源证明核实；几何证据不足时，可以单独计算哈希。

## 贡献

反馈问题时附最小合成数据对与实际/预期结果，避免上传未公开影像。执行 `python -m pip install ".[dev]"`、`python -m pytest tests/ -v` 验证。

[提交问题](https://github.com/llwwx/SCEL-HSI/issues) · [MIT 许可证](LICENSE)
