# 原始 L-BFGS 子问题精度实验复现

本目录对应 2026 年 12 月稿件 *Certifying Original L-BFGS Subproblems after Moreau Smoothing*。从仓库根目录进入本目录再运行命令。根目录的同名脚本用于历史实验。

## 先检查论文中的结果

建议使用 Python 3.12 的独立环境。校验文件只需 Python 标准库，安装依赖后可离线复现。

```sh
cd anor_20261218
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py audit
python reproduce.py figures
```

- `verify` 校验 863 个实验源文件和数据文件、三批源码的哈希、记录条数和数据集。请保留文件原始字节和换行符。
- `audit` 根据原始记录重算统计量，检查 840 组向量和 360 次完整求解，并用另一种方程重算 960 个参考结果。它还会运行谱界检查和两组消融统计。运行时请保持 Python 断言开启。
- `figures` 在当前实验目录生成或更新两张 PDF 图。默认优先使用 Windows Arial，其他环境可用 ReportLab 自带字体，也可以设置 `ANOR_FONT` 和 `ANOR_BOLD` 指定字体路径。

## 从头运行

```sh
python reproduce.py rerun --out runs/repeat01
python compare.py runs/repeat01
python reproduce.py pilot --out runs/pilot01
```

每次指定一个尚不存在的目录。第一条命令使用两套不同的源码快照，依次运行开发批、新种子批、参考解检查、消融和临界容差实验，最后打印审计和汇总结果。第三条命令单独运行预实验，可按需执行。

第二条命令适用于相同数值环境，逐行核对五份记录及 840 组向量。只忽略顶层的计时字段 `seconds` 和 `generation`。更换 CPU、BLAS 或软件版本可能改变临界点的判断，应对照差异分析。原始实验使用 Windows 11、Python 3.12.16、NumPy 2.3.5 和 OpenBLAS 0.3.30，脚本请求单线程。不要将不同批次耗时合并。

## 如何读结果

- 论文表 1 的 SSN 列使用每档 60 个开发模型。其余列使用两批合计 120 个参考解。两组中位数对应不同样本。
- 表 2 的每批 120 个组合来自 60 个模型和两个容差。立即换参在两批分别有 3 个和 2 个组合达到上限。延迟换参在新种子批全部通过，使用 1085 个牛顿方向，几何缩减用了 1306 个。原始计时中直接残差牛顿法在这 120 个组合上均快于延迟换参。
- 表 S6 的两组事后消融保留了简化规则。去掉排除判据后，比例规则得到相同的工作计数，实验无法确认排除判据带来了独立的加速效果。
- [英文说明](README.md)列出各表、图和原始记录的位置，并注明 [UCI WDBC 数据来源及许可](README.md#data-and-attribution)。[结果适用范围](SCOPE.md)给出理论条件与实现的对应关系。

引用时请记录 Git 提交号、运行环境、使用的批次以及与原始方案的差异。
