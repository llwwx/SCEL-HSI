# SCEL-HSI · 高光谱数据集去重与来源审计

[English](README.md) · [合成数据可复现示例](examples/verify_identity.py) · [测试](tests/)

无需训练的命令行与 Python 工具，用于识别数值一致的数据立方体、同一影像但标签掩膜不同的样本，以及可能由裁剪、旋转、重采样或光谱变换产生的重复场景。仅审计，不修改原始数据。

## 安装与快速开始

Python 3.9+，依赖 NumPy、SciPy、OpenCV（headless）。

```bash
python -m pip install .
python examples/verify_identity.py
scel-hsi audit ./datasets/hsi/ --check-masks -t 0.75 -o audit_report.csv
scel-hsi hash ./Stone.mat ./Cri.mat
```

合成示例构造同一组数值的 uint16 与 float64 数据立方体，验证两者的哈希一致性。实际数据集分析请指定本地文件。

## 输出解释

- `exact_identity`：立方体数值完全一致。
- `same_cube_diff_mask`：立方体一致，真值掩膜存在差异。
- `candidate`：几何匹配与光谱相似度支持可能的变换关系，仍需结合来源记录确认。
- `not_linked`：当前证据未建立匹配。

## 适用范围

不匹配镜像翻转；重叠很小（小图幅的约 1/3 以下）或无纹理裁剪可能被拒绝。设计面向数十至数百个场景的小中型基准集合。详见 [English README](README.md)。

## 验证

```bash
python -m pip install ".[dev]"
python -m pytest tests/ -v
```

许可证：MIT。
