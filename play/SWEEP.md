# 闭环与离线实验工具（play/）

这一组脚本复现论文第 3 章的离线 GP 对比，以及第 4.6.2 节的闭环消融、在线学习、
跨域与方差感知实验。所有命令都在**仓库根目录**执行（代码里的路径都是相对路径）。

> 文档只描述当前代码的实际行为；论文中的图号/表号以脚本 docstring 与提交记录为准。
> 如果某个脚本的 docstring 与代码不一致，本文按代码记录，并在“注意事项”里标出差异。
>
> 闭环仿真的核心仍是 `play/mpc_closed_loop.py` 的 `SimulationRunner`；本目录脚本都复用它，
> 只是负责场景、种子、日志和图表编排。

## 前置条件

- conda 环境 `ai`（Python 3.12.4 / numpy 1.26.4 / casadi 3.6.7 / GPy 1.13.2），
  与 `GUIDE.md` 第 2 节一致；
- 仓库根目录执行；`config/track/full_track_opt.yaml` 存在；
- 需要镜像赛道时，`config/track/full_track_mirror.yaml` 已生成（可用
  `play/make_mirror_track.py` 重新生成）。

```bash
conda activate ai
python -c "import numpy, casadi, GPy; print('deps ok')"
```

---

## 1. 脚本索引

| 脚本 | 用途 | 论文位置 | 主要产物 |
| --- | --- | --- | --- |
| `play/pipeline_sweep.py` | 名义 MPC 录制 → 构造训练文件 → GPy 训练 → 闭环消融 | 4.6.2 | `log/record/<tag>.txt`、`log/processed_data/<tag>.txt`、`log/sweep/<tag>_ablation.csv`、`<tag>_params.txt` |
| `play/sweep_closed_loop.py` | 只用已有模型跑消融矩阵（不录制/训练） | 4.6.2 | `log/sweep/<tag>.csv`（追加） |
| `play/compare_updates.py` | 8 种在线更新规则对比 | 4.6.2 在线更新 | `log/sweep/updates_<scenario>.csv` |
| `play/cross_domain.py` | 在赛道 A 训练、赛道 B（镜像）部署 | 跨域实验 | `log/sweep/<tag>_<scenario>.csv`、`cross_train_params.txt` |
| `play/unlearn_rounds.py` | 故障工况训练 → 正常工况多轮部署/遗忘 | 4.6.2.3 | `log/sweep/<tag>_rounds.csv`（默认 `ul_rounds.csv`）、`online_learning_rounds.pdf` 等 |
| `play/rule_rounds.py` | 3 种更新规则 × 增量/非增量 × 有/无噪声，各 10 轮 | 4.6.2.3 + 更新规则对比 | `log/sweep/<tag>_rounds.csv`（默认 `rr_rounds.csv`） |
| `play/aware_sweep.py` | 方差感知权重扫描（延迟工况，噪声开/关） | 表 4.4 | `log/sweep/aware_sweep.csv` |
| `play/aware_scenarios.py` | 方差感知权重在跨域/错误先验场景下的扫描 | 4.6.2 应力场景 | `log/sweep/aware_<case>.csv` |
| `play/dump_trajectories.py` | 重放指定工况并导出轨迹 npz | 4.6.2 插图 | `log/sweep/traj/*.npz` |
| `play/make_figures.py` | 由 npz 画轨迹图/误差图（PDF） | 4.6.2 插图 | `sim_traj_*.pdf`、`sim_err_*.pdf` |
| `play/eval_residual.py` | 残差预测精度（噪声开/关）与残差图 | 表 4.2、图 4.5/4.8 | `log/sweep/residual_<scenario>.csv`、`sim_residual_*.pdf` |
| `play/probe_wheel.py` | 名义 MPC 横向误差 vs 轮速效率 η_L | 参数选择 | 终端输出 + `log/sweep/probe_<η>.txt` |
| `play/probe_gp_alignment.py` | 检查 GP 预测与残差的时间对齐 | 指标定义 | 终端输出 |
| `play/probe_var_ratio.py` | 镜像赛道上后验方差比分布 | 选择 `variance_ratio` | 终端输出 |
| `play/pred_benchmark.py` | 纯预测对比：Exact / DTC / FITC / variational FITC | 3.4，表 3.1/3.2 | 终端表格 |
| `play/toy_benchmark.py` | 一维 toy 在线学习对比 | 3.5，表 3.3–3.5 | 终端表格 |
| `play/four_gp_figure.py` | 四种 GP 的预测对比图 | 图 3.2 | `compare_4gp.png` |
| `play/trained_figure.py` | DTC 训练前/后对比 | 图 3.3 | `trained.png` |
| `play/toy_figures.py` | toy 在线学习对比图 | 第 3 章插图 | `<name>.png` |
| `play/replot_rounds.py` | 从 CSV 重画轮次曲线（可读标签） | 4.6.2.3 | `lateral_error.pdf`、`heading_error.pdf` |
| `play/make_mirror_track.py` | 生成镜像赛道 yaml | 跨域实验 | `config/track/full_track_mirror.yaml` |
| `play/_agg.py` | 汇总 `<tag>_ablation.csv` 为均值±标准差 | 4.6.2 表格 | 终端输出 |
| `play/_agg2.py` | 汇总 `updates_<scenario>.csv` | 在线更新表格 | 终端输出 |

---

## 2. 第 4 章：闭环 / 在线学习实验

### 2.1 一条龙：`pipeline_sweep.py`

对单个工况执行：

1. 名义控制器（`gpr_method = -1`）录制残差数据；
2. 把录制数据转成 GP 训练文件（12 维特征 + 2 维响应 + `2M` 行诱导输入）；
3. 用 GPy 训练两个 FITC 稀疏 GP，保存超参数；
4. 用该工况模型跑闭环消融：

```text
nominal          (-1, F, F)  名义 MPC，不含 GP
gp0_frozen       ( 0, F, F)  零阶 GP，后验冻结
gp0_update       ( 0, T, F)  零阶 GP，在线后验更新
gp0_update_add   ( 0, T, T)  零阶 GP，在线更新 + 扩诱导点
gp1_update_add   ( 1, T, T)  一阶 GP，在线更新 + 扩诱导点
```

常用命令：

```bash
# 延迟工况，3 个随机种子
python -m play.pipeline_sweep --scenario delay --tag delay3 --repeats 3

# 单侧驱动力不足工况；论文基线用 eta_L = 0.925
python -m play.pipeline_sweep --scenario bad_wheel --tag bad_wheel925 \
    --wheel-left 0.925 --repeats 3
```

参数：

- `--scenario {delay,bad_wheel}`（必填）
- `--tag`：产物前缀，默认等于 scenario
- `--repeats`：每个 variant 的种子数（0..N-1）
- `--variants`：默认全部 5 个
- `--restarts`：GPy `optimize_restarts` 次数（默认 3）
- `--window` / `--gap` / `--n-inducing`：默认 3 / 0 / 40
  - 当前 `GaussianModel` 按 `input_window*4` 构造特征，`gap>0` 会让训练特征变成
    `4*(window-gap)`、与控制器不一致；除非同时改控制器 `input_window`，否则保持 `--gap 0`。
- `--wheel-left`：覆盖 bad_wheel 的 η_L（`SCENARIOS` 默认 0.975；论文基线需显式 0.925）
- `--no-noise`：录制与消融都关闭仿真过程噪声，得到完全确定性的流水线（同一种子重跑结果一致）

产物：

```text
log/record/<tag>.txt                 录制原始数据：Δv Δω v ω a δ
log/processed_data/<tag>.txt         特征+响应 + 2M 行诱导输入
log/sweep/<tag>_ablation.csv         每个 (variant × seed) 一行
log/sweep/<tag>_params.txt           训练超参数（data= / n= / gp0= / gp1=）
log/sweep/record_<tag>.txt           名义录制控制器日志
log/sweep/mpc_<scenario>_<variant>_<seed>.txt
```

约定：

- 训练/部署必须来自**同一工况**；`pipeline_sweep` 已保证。
- 训练时 `normalizer=False`（不随 yaml 的 `normalize_y` 走）；`GaussianConfig.params`
  为 `[noise_var, rbf_var, length_1..12]`。
- `R = diag(0.1, 0.1)`、`max_input = [1.0, 1.5]`，与 4.6.2.1 一致。

### 2.2 只用已有模型：`sweep_closed_loop.py`

不录制/训练，直接使用 `config/mpc/linear_mpc_frenet.yaml` 的 `gaussian.path`
和现有模型跑消融；CSV 采用**追加**模式，同 tag 重跑会产生重复行。

```bash
python -m play.sweep_closed_loop --tag smoke --variants nominal \
    --scenarios delay --repeats 1

python -m play.sweep_closed_loop --tag full --repeats 3 --paper-params
```

参数：

- `--tag`：CSV 文件名（`log/sweep/<tag>.csv`）
- `--variants` / `--scenarios` / `--repeats` / `--seed0`
- `--read-model`：从 `log/save_*.npy` 加载，而不是现场 fit
- `--paper-params`：强制 `R=diag(0.1,0.1)`、`max_input=[1.0,1.5]`

### 2.3 在线更新规则：`compare_updates.py`

在同一份训练模型上比较 7 个配置：

```text
nominal / frozen / osvgp / osvgp_add / first / bijl / agp
```

依赖 `pipeline_sweep` 生成的 `<params-tag>_params.txt`：

```bash
python -m play.compare_updates --scenario delay --params-tag delay3 --repeats 3
python -m play.compare_updates --scenario bad_wheel --params-tag bad_wheel925 --repeats 3

# 关闭仿真噪声：种子不再起作用，每个配置只有一次确定性结果
python -m play.compare_updates --scenario delay --params-tag delay3 --no-noise --repeats 1
```

参数：`--scenario`、`--params-tag`、`--variants`、`--repeats`、`--no-noise`。

> `--no-noise` 只关闭**仿真过程噪声**，训练数据仍是原来那份（带噪录制）。
> 若要让训练数据也干净，需先用 `pipeline_sweep --no-noise` 重新录制/训练，
> 再用新的 `--params-tag` 跑本脚本。

产物：`log/sweep/updates_<scenario>.csv`、`log/sweep/upd_<scenario>_<variant>_<seed>.txt`；
加 `--no-noise` 时后缀为 `updates_<scenario>_nonoise.csv` 与 `..._<seed>_nonoise.txt`。

更新规则（`gaussian.update_method`）：

| 值 | 行为 | 论文中的名字 |
| --- | --- | --- |
| `vfe` | 秩一变分/卡尔曼式后验更新（默认），`lambda_` 作为遗忘因子 | OSVGP |
| `bijl` | Bijl & van Wingerden 的非变分 FITC 秩一更新 | Bijl |
| `window` | `add_new_data` + `remove_data(1)` 的 FIFO 滑窗（窗口长度见下） | AGP / ASGP |

> 原先的 `update_method="agp"`（变分更新 + 遗忘 + 按边际贡献加/删诱导点）**已删除**：
> 它不在论文里，而且剪枝实现有两个缺陷（把下标当删除个数、剪枝时 `fit()` 重置后验）。
> 论文中的 AGP 就是 `window`。诱导点扩充是**所有规则共用**的一个开关（`add_mu_su`），
> 只加不删——剪枝需要整模型重拟合，超出控制周期预算。

**`window` 的窗口长度不是常数 400，也不是超参数**：每步先 `add_new_data`（N+1），
再 `remove_data(1)`（`keep[1:] = True`，丢**最旧**的 1 条），所以长度恒等于
**初始训练样本数 N**，即录制文件里的可用特征行数。在 4.6.2.3 协议下约 391–392 条
（≈19.6 s @ 50 ms）。由于一轮 episode 是 400 步，**一轮之内训练集几乎被完全轮换一次**，
这也是滑窗在这类“遗忘错误先验”任务上特别有效的原因。

#### 无噪声对照（种子失效）

关闭仿真噪声后闭环完全确定，同一种子重复运行结果**逐位相同**，因此每格只有一个数，
不再有 `±` 标准差；3 次重复也就失去意义。这组对照用来判断“哪种规则更好”的排序
是否依赖噪声平均效应。两种口径：

| 口径 | 录制/训练 | 部署 | 命令 |
| --- | --- | --- | --- |
| A：仅部署去噪 | 原带噪模型（`delay3` / `bad_wheel925`） | `--no-noise` | `compare_updates ... --no-noise` |
| B：全流程去噪 | `pipeline_sweep --no-noise` 重新训练 | `--no-noise` | 先 `pipeline_sweep --tag X_nonoise --no-noise`，再 `compare_updates --params-tag X_nonoise --no-noise` |

`mean|d|`（mm），单次确定性运行：

| 配置 | A: delay | A: bad_wheel | B: delay | B: bad_wheel |
| --- | --- | --- | --- | --- |
| `nominal` | 42.48（发散） | 30.26 | 42.48（发散） | 30.26 |
| `frozen` | 1.78 | 2.60 | 1.29 | 1.37 |
| `osvgp` | **1.24** | **1.34** | 1.05 | **1.26** |
| `osvgp_add` | 1.24 | 1.34 | 1.05 | 1.26 |
| `first` | 1.64 | 1.41 | **0.76** | 1.66 |
| `bijl` | 1.33 | 2.63 | 1.70 | **81.36（发散）** |
| `agp` | 1.79 | 1.42 | 1.01 | 1.35 |

> 这两张表是 `update_method="agp"` 被删除**之前**的产物；当时 `agp` 指“加/删诱导点”的实现，
> `agp_window` 指滑窗。现在 `agp` 就是滑窗，所以上表里 `agp_window` 一行对应今天的 `agp`，
> 而旧 `agp` 一行已无法复现。

读法与注意：

- 去噪后 `bijl` 不再占优：口径 A 的延迟工况从 1.13 退到 1.33，口径 B 进一步退到 1.70；
  口径 B 的驱动力不足工况直接在 136 步发散（`lat_error = 0.512`）。
- `osvgp` 在四个格子里都保持在 1.05–1.34 mm，是唯一始终稳定且处于前列的规则。
- 口径 B 下 `first`（0.76 mm）在延迟工况最好，但在驱动力不足工况反而不如 `osvgp`（1.66 vs 1.26），
  说明一阶近似的收益依赖失配类型，不是普遍优势。
- 这些差值已降到亚毫米量级，单次确定性运行**无法**给出显著性；只能作为“排序是否稳健”的参考，
  不能替代带噪的多次重复。`bijl` 的发散应单独看待，见下条。

> `bijl` 在口径 B 的驱动力不足工况发散是可复现的数值问题：该更新是非变分的 FITC 矩匹配，
> 每步除以逐点条件方差 `Ktt_diag - Qtt_diag + variance`，而该模型训练出的噪声方差接近 0
> （`~1e-20`），一旦查询点落在诱导点附近，`1/diag` 会被放大，均值随之冲出可行域。
> 变分递推（`vfe`）带有正则化，未出现该现象。结论：Bijl 规则在无噪声、极低似然噪声的
> 模型上不稳健，使用前应加数值保护（方差下限/更新裁剪）。

### 2.4 跨域：`make_mirror_track.py` + `cross_domain.py`

`make_mirror_track.py` 把赛道沿 x 轴镜像（`y / yaw / curvature / omega / acc_omega` 反号），
动力学和故障不变，只翻转曲率方向：

```bash
python -m play.make_mirror_track \
    --src config/track/full_track_opt.yaml \
    --dst config/track/full_track_mirror.yaml
```

`cross_domain.py` 在训练赛道录制/训练，在测试赛道（默认镜像）部署：

```bash
python -m play.cross_domain \
    --train-track config/track/full_track_opt.yaml \
    --test-track  config/track/full_track_mirror.yaml \
    --scenario delay --tag cross --repeats 3
```

参数：

- `--scenario`：训练/部署共用故障（`delay` / `bad_wheel` / `normal`）
- `--train-scenario` / `--test-scenario`：可分别覆盖
- `--criterion {subspace,variance}`、`--ratio`（默认 3.5）
- `--rounds > 1`：多轮保存/加载（`log/save_round_*`）
- `--variants`：默认 7 个（nominal/frozen/osvgp/osvgp_add/first/bijl/agp）

产物：`log/sweep/<tag>_<scenario>.csv`、`log/sweep/<tag>_train_params.txt`、
`log/sweep/cd_<scenario>_<variant>_<seed>.txt`。

### 2.5 多轮遗忘/反学习：`unlearn_rounds.py`

流程（对应 4.6.2.3）：

1. 用异常工况（`bad_wheel, wheel_left=0.925`）录制并用名义控制器训练；
2. 在正常工况（`bad_wheel=False`）连续部署 `--rounds` 轮：
   - 第 0 轮：现场 fit，**不做在线更新**；
   - 第 r>0 轮：加载上一轮保存的模型，做变分更新（incremental 变体再加诱导点）；
3. 四类对比：`trained/default` 超参数 × `non-inc/inc`。

```bash
python -m play.unlearn_rounds --rounds 10 \
    --figure-dir ../zjuthesis/figure/gpmpc
```

参数：`--rounds`（默认 10）、`--restarts`（默认 2）、`--tag`（默认 `ul`）、
`--figure-dir`（可选）。

产物：

```text
log/sweep/<tag>_rounds.csv
log/sweep/ul_<class>_<round>.txt
log/save_<tag>_<class>_0.npy / _1.npy   （每轮覆盖，用于下一轮加载）
<figure-dir>/online_learning_rounds.pdf
<figure-dir>/lateral_error.pdf
<figure-dir>/heading_error.pdf
```

> 默认 `--tag ul`，所以是 `log/sweep/ul_rounds.csv` 和 `log/save_ul_<class>_{0,1}.npy`。

### 2.6 规则 × 增量 × 噪声的多轮对比：`rule_rounds.py`

把 4.6.2.3 的轮次协议与“不同更新规则”对比合在一起，对应 4.6.2.4。

**6 条 arm = 3 种规则 × {不扩点, 扩点}**，名称与论文一致：

```text
osvgp      OSVGP（秩一变分递推）              update_method="vfe"
osvgp_add  OSVGP + 诱导点扩充
bijl       Bijl 矩匹配递推                    update_method="bijl"
bijl_add   Bijl + 诱导点扩充
agp        AGP（定长数据滑窗）                update_method="window"
agp_add    AGP + 诱导点扩充
```

扩充是**所有规则共用**的一个开关（`add_mu_su`）：同一个 `check_new_inducing_var` 判据
（超过先验方差的 1%）走同一个 `add_new_inducing`，**只加不删**。不加删点是因为剪枝要整模型
`fit()` 重拟合，远超控制周期预算。上限是 `3 × inducing_data_number = 120`；
默认超参数下判据几乎每步触发，所有 `*_add` arm 的 `M` 都会顶到 120。

**4 个情景 = 2 种异常训练工况 × 2 条部署轨迹**：

| 情景 | 录制/训练 | 部署轨迹 | 模型要“忘掉”的东西 |
| --- | --- | --- | --- |
| `bad_wheel` / `same` | `η_L=0.925`，`delay=1` | 原赛道 | 单侧驱动力不足的持续偏差 |
| `bad_wheel` / `cross` | 同上 | 镜像赛道 | 偏差 + 曲率方向翻转 |
| `delay` / `same` | `delay_window=2`，无故障 | 原赛道 | 50 ms 延迟（缓冲 1 步）的补偿 |
| `delay` / `cross` | 同上 | 镜像赛道 | 延迟补偿 + 曲率方向翻转 |

部署一律是**正常工况**（`delay_window=1`、无故障）。默认**只跑有噪声**、每条 arm 一次
（不做多种子），共 6 × 4 × 10 = 240 个 episode。

轮次协议与 2.5 相同：在异常工况录制并训练，然后在**正常工况**连续跑 `--rounds` 轮；
第 0 轮现场 fit 且不做在线更新，第 r≥1 轮读取上一轮保存的模型继续更新。

### 超参数口径：默认用「未训练」的那组

`--params {default,trained}`，**默认 `default`**：

| 值 | 含义 |
| --- | --- |
| `default` | 4.6.2.3 的 “default” 类：`[noise_var=1e-8, signal_var=1.0, lengthscale=1.0×12]`，先验几乎无信息 |
| `trained` | GPy 在录制数据上以最大边缘似然拟合出的超参数 |

为什么默认用 `default`：轮次协议要考察的是**在线更新能否替换掉错误先验**。
如果超参数已经训练好，先验本就贴合残差，第 0 轮误差就很小，留给更新规则的
改进空间很小，甚至一个误触发的诱导点就会让结果变差——那时比较的是
“先验已经很准时的微调能力”，而不是“自适应能力”。

两种口径的**录制数据与诱导点输入完全相同**（同一次 `train_from_record`），
只替换核超参数，因此可以直接对比。

```bash
# 默认：6 条 arm × 4 个情景，各 10 轮，有噪声，未训练超参数
python -m play.rule_rounds --rounds 10

# 只跑同域（原赛道）/ 只跑跨域（镜像赛道）
python -m play.rule_rounds --rounds 10 --tracks same
python -m play.rule_rounds --rounds 10 --tracks cross

# 只跑某一种异常工况
python -m play.rule_rounds --rounds 10 --train-scenarios delay

# 只跑 3 条不扩点的 arm
python -m play.rule_rounds --rounds 10 --no-expand

# 用 GPy 训练出的超参数 / 关闭噪声
python -m play.rule_rounds --rounds 10 --params trained
python -m play.rule_rounds --rounds 10 --no-noise

# 滑窗长度敏感性（window_size=0 表示保留整份训练集）
python -m play.rule_rounds --rounds 10 --rules agp --window-size 100 --tag wsw_100
```

参数：`--rounds`（默认 10）、`--restarts`（默认 2）、
`--params`（默认 `default`）、`--train-scenarios`（默认两种）、`--tracks`（默认两条）、
`--rules`（默认三种）、`--no-expand`、`--window-size`（默认 0）、
`--tag`（默认 `rr_<params>`）、`--no-noise`。

#### 结果（`--tag six_rules`，诱导点上限 `3 × 40 = 120`）

产出：`log/sweep/six_rules_rounds.csv`、`six_rules_summary.csv`、`six_rules_summary.md`、
`six_rules_figures/*.pdf|png`（8 张图，每张 6 条曲线），由 `play/plot_rule_rounds.py` 绘制。
改过上限后可用 `--add-only --tag <tmp>` 只重跑扩点臂，再用 `play/merge_rule_rounds.py`
合并回主 CSV，避免整批重跑。

横向误差 `mean|d|`（mm，mean(r1–9) / 第 9 轮）：

| arm | bad_wheel·same | bad_wheel·cross | delay·same | delay·cross |
| --- | --- | --- | --- | --- |
| `osvgp` | 18.25 / 3.79 | 2.66 / **2.67** | 5.82 / **3.00** | 5.88 / 2.48 |
| `osvgp_add` | 4.56 / 3.36 | 14.81 / 18.15 | 8.13 / 8.39 | 7.43 / 7.29 |
| `bijl` | 18.17 / 4.93 | 2.80 / 3.31 | 7.75 / 4.06 | 7.90 / **2.23** |
| `bijl_add` | 67.34 / 38.27 | 92.62 / 89.37 | 64.23 / 77.88 | 69.79 / 54.16 |
| `agp` | 9.24 / 1.64 | 15.32 / 27.77 | 20.15 / 17.70 | 16.57 / 14.26 |
| `agp_add` | 3.94 / **1.45** | 4.48 / **1.62** | 8.46 / 10.36 | 10.03 / 16.36 |

要点：

- **上限收到 120 后 `agp_add` 在轮子异常两档反超**（1.45 / 1.62 mm），耗时也从 79–98 ms
  降到 37–52 ms；但延迟两档反而变差（7.51→10.36、9.93→16.36）。
- **`osvgp_add` 变差**（bad_wheel·cross 5.70→18.15）。说明“最优 `M`”依规则而定，
  不存在统一的上限。
- **`bijl_add` 仍发散**（38–89 mm），只是从 130–264 mm 缩小约 3 倍；不能作为可用方案。
- 不扩点的三条 arm 完全不受影响（`M=40`，与上一版逐位一致），可直接跨版本对比。

#### 历史结果：旧版 3 规则 × 2 工况（仅供参考）

这些表来自 `update_method="agp"` 被删除之前的运行，arm 名与现在不同
（`vfe-noninc`→`osvgp`，`window-noninc`→`agp`），且当时只跑了有/无噪声两档、不含跨域。

第 9 轮 `mean|d|`（mm，未训练超参数）：

| 配置 | 驱动力不足·有噪 | 驱动力不足·无噪 | 延迟·有噪 | 延迟·无噪 |
| --- | --- | --- | --- | --- |
| `vfe-noninc` | 3.79 | 23.94 | 3.00 | 2.62 |
| `vfe-inc` | 2.69 | 5.29 | 5.70 | **1.89** |
| `bijl-noninc` | 4.93 | 22.47 | 4.05 | 2.70 |
| `window-noninc` | **1.64** | **2.31** | 17.70 | 15.82 |

结论：**滑窗只在“静态偏差”型失配（轮子异常）上占优；在“动态记忆”型失配（通信延迟）上，
它是所有规则里最差的，而且不是长度问题**——见下一节的长度扫描。

#### 滑窗长度扫描（有噪，第 9 轮 `mean|d|`，mm）

| 场景 | W=50 | W=100 | W=200 | W=391（整份训练集） |
| --- | --- | --- | --- | --- |
| 驱动力不足 | 88.41 | 2.88 | 2.21 | **1.64** |
| 延迟 | 105.32 | 17.12 | 30.58 | 17.70 |

- 在可用区间内**越长越好**（88 → 2.88 → 2.21 → 1.64），所以“窗口长度≈episode 长度”
  不是它占优的原因；占优来自“数据量足够 + 一轮内仍能把旧数据换掉”。
- 存在**下限**：W=50（2.5 s）时 FIFO 缓冲太小，后验不稳定，延迟工况有 5 轮直接撞上
  0.5 m 的终止判据。
- 延迟工况在任何长度下都远差于 `vfe`，说明它缺的不是“更长的记忆”而是“结构化的历史”：
  延迟补偿依赖“过去若干步指令 → 当前残差”的相关性，截断窗口会把这种相关性
  一起丢掉。

产物：

```text
log/sweep/<tag>_rounds.csv                    # 每 (情景 × arm × 轮次) 一行
log/sweep/<tag>_summary.csv                   # 每 (情景 × arm) 一行，均值/第9轮/最终 M/耗时
log/sweep/<tag>_train_<scenario>_n_params.txt # 各训练工况的 GPy 拟合超参数
log/sweep/rr_<tag>_<scenario>_<track>_<arm>_n_<round>.txt  # 每轮控制器日志
log/save_<tag>_<scenario>_<track>_<arm>_0.npy / _1.npy
```

> `--params default` 时 CSV 里的数值用未训练超参数，但 `*_params.txt` 记录的仍是
> GPy 的拟合结果（训练过程的副产物）；需要区分请看在 `<tag>`（`rr_default` / `rr_trained`）。

CSV 字段：`train_scenario, test_track, arm, rule, incremental, noise, round, steps,
terminated, mean_lat, max_lat, mean_head, max_head, m_final, ms_per_step`。

汇总字段：`train_scenario, test_track, arm, mean_lat_r1_9, mean_lat_r9, max_lat_r1_9,
mean_head_r1_9, mean_head_r9, m_final, ms_per_step`（误差单位 mm）。

注意：

- 每条 arm 只跑一次、只跑有噪；需要无噪对照时加 `--no-noise`（确定性，种子失效）；
- 第 0 轮对同一情景内所有 arm 都相同（不更新、不扩点），可作为一致性检查；
- 扩点走全量 `add_new_inducing`，滑窗规则不需要额外的 `sync_cholesky()`；
- 默认超参数下扩充判据会频繁触发，`M` 可从 40 涨到 240 左右，**单步耗时随之上升**
  （滑窗 + `M≈239` 实测约 115 ms/步，已超出 50 ms 控制周期）。

### 2.7 方差感知权重

#### `aware_sweep.py`（表 4.4，延迟工况）

一阶 GP-MPC，`(lambda_v, lambda_omega)` 取 `0, 0.05, 0.1, 0.25, 0.5`，
分别在 `add_noise=True/False` 下扫描：

```bash
python -m play.aware_sweep --params-tag delay3 --repeats 1
```

产物：`log/sweep/aware_sweep.csv`、`log/sweep/aware_<lam>_<n|nn>.txt`。

> 脚本 docstring 里的候选值 `{(0,0),(1,1),(5,5),(10,10)}` 已过时；以 `LAMBDAS` 为准。

#### `aware_scenarios.py`（跨域/错误先验）

```bash
python -m play.aware_scenarios --case cross
python -m play.aware_scenarios --case unlearn0
```

- `cross`：`delay3` 模型 + 镜像赛道（回归量超出训练支撑，方差更大且分布不均）；
- `unlearn0`：`bad_wheel925` 模型 + 正常工况、不做在线更新（错误先验）；
- 两者 `lambda = 0, 1, 5, 10`。

产物：`log/sweep/aware_<case>.csv`、`log/sweep/aws_<case>_<lam>.txt`。

### 2.8 轨迹、图与残差精度

#### `dump_trajectories.py`

读取 `log/sweep/<tag>_params.txt`，重放三个配置（`nominal / gp0 / gp1`）：

```bash
python -m play.dump_trajectories --scenario delay --tag delay3
python -m play.dump_trajectories --scenario bad_wheel --tag bad_wheel925
```

产物：`log/sweep/traj/<scenario>_<name>.npz`（`state / sim_path / control / ref`）。

#### `make_figures.py`

```bash
python -m play.make_figures --outdir ../zjuthesis/figure/gpmpc
```

读取 `log/sweep/traj/*.npz`，输出 4 个 PDF：

```text
sim_traj_delay.pdf, sim_err_delay.pdf,
sim_traj_badwheel.pdf, sim_err_badwheel.pdf
```

#### `eval_residual.py`

用训练后验在日志里的 `GPR Input` 上重新预测，并与同一步的
`Delta State Nominal` 比较；分别在噪声开/关下跑：

```bash
python -m play.eval_residual --scenario delay --params-tag delay3 \
    --figure-dir ../zjuthesis/figure/gpmpc
python -m play.eval_residual --scenario bad_wheel --params-tag bad_wheel925 \
    --figure-dir ../zjuthesis/figure/gpmpc
```

产物：`log/sweep/residual_<scenario>.csv`、`log/sweep/res_*.txt`、`sim_residual_*.pdf`。

---

## 3. 第 3 章：离线 GP 对比

### 3.1 纯预测：`pred_benchmark.py`

数据：`[0,20]` 上 51 个 `x sin x + 0.33` 噪声样本，11 个诱导点，预测网格 `[-5,25]`。
对比 Exact GP / DTC / FITC / variational FITC，并额外打印训练点上（含噪/无噪）的误差；
表 3.2 还包含 DTC 超参与诱导点联合优化前后的结果。

```bash
python -m play.pred_benchmark
```

无文件输出，指标打印到终端（RMSE / MAE / NLL / ms）。

### 3.2 Toy 在线学习：`toy_benchmark.py`

两种设置：

- `same`：训练/更新都在 `[0,20]`，更新目标变为 `0.33 x sin x`（表 3.3）；
- `cross`：训练 `[0,10]`、更新 `[5,20]`，目标 `0.3 x sin x`（表 3.4/3.5）。

方法：

```text
osvgp   SparseFITCGP.update             （秩一/变分）
bijl    SparseFITCGP.update_mu_su_bijl  （非变分 FITC）
agp     add_new_data/remove_data，lambda=0.99（滑窗，即论文中的 AGP）
```

```bash
python -m play.toy_benchmark
python -m play.toy_benchmark --repeats 20
python -m play.toy_benchmark --cases same cross --incremental
```

> `--incremental` 对三条规则用**同一个**扩充判据（`check_new_inducing_var` 超过先验方差的 1%），
> 只加不删。原来的 `standard`（其实是用 FITC 冒充的“标准 GP”）和 `agp_addrm`
> （每步重拟合的“真 AGP”）已从脚本中删除：前者名不符实，后者计算量太大、论文未采用。
> 需要精确 GP 基线时用 `play/pred_benchmark.py` 里的 `ExactGP`。

### 3.3 图 3.2 / 图 3.3

```bash
python -m play.four_gp_figure --outdir ../zjuthesis/figure/gpmpc   # compare_4gp.png
python -m play.trained_figure --outdir ../zjuthesis/figure/gpmpc   # trained.png
```

- `four_gp_figure`：Exact / DTC / FITC / variational FITC，同一数据、同一 11 个诱导点；
- `trained_figure`：DTC 训练前（未优化）vs 训练后（超参 + 诱导位置联合优化，
  5 次 restart），两栏诱导点数相同；
- 两图都把视野限制在数据区，避免稀疏模型在数据外的方差带把坐标轴拉爆。

### 3.4 Toy 对比图：`toy_figures.py`

```bash
python -m play.toy_figures --outdir ../zjuthesis/figure/gpmpc \
    --name compare_in_same
python -m play.toy_figures --outdir ../zjuthesis/figure/gpmpc \
    --name compare_cross --incremental
```

- `--name` 只用于决定 case（`compare_in_same` → `same`，其他 → `cross`）和输出文件名；
- 输出 `<name>.png`；四宫格顺序为 before / Bijl / OSVGP / ASGP。

### 3.5 重画轮次曲线：`replot_rounds.py`

从 `log/sweep/ul_rounds.csv` 重画 `lateral_error.pdf` / `heading_error.pdf`。

```bash
python -m play.replot_rounds
```

> 该脚本把 CSV 和输出目录写成了**绝对 Windows 路径**；换机器/换目录前先改
> `CSV` 与 `OUT`。

---

## 4. 探针与诊断

这些脚本用于“选参数/定义指标”，不是正式实验，路径多为硬编码。

### `probe_wheel.py`

名义 MPC（`gpr_method=-1`）在 `η_L = 0.975/0.95/0.925/0.90` 下的横向/航向误差：

```bash
python -m play.probe_wheel
```

输出到终端和 `log/sweep/probe_<η>.txt`。脚本里硬编码了一组旧 GP 参数和
`log/processed_data/bad_wheel.txt`；数据/参数变化后需要同步更新。

### `probe_gp_alignment.py`

检查训练后的 GP 预测对应的是未来第几步：把日志里的 `GPR Input` 送进模型，
对 `shift = 0..4` 计算与 `Delta State Nominal` 的误差，用来确定残差指标的时间对齐。

```bash
python -m play.probe_gp_alignment
```

依赖 `log/sweep/res_delay_gp0_n.txt` 和 `log/sweep/delay3_params.txt`。

### `probe_var_ratio.py`

在镜像赛道的运行日志上，统计后验预测方差相对训练集参考方差 `var_ref` 的比值分布，
用于选择 `inducing_criterion="variance"` 时的 `variance_ratio`。

```bash
python -m play.probe_var_ratio
```

依赖 `log/sweep/cd_delay_osvgp_add_0.txt` 和 `log/sweep/cross_train_params.txt`
（先跑 `cross_domain`）。

---

## 5. 辅助脚本

### `make_mirror_track.py`

见 2.4。输出 `config/track/full_track_mirror.yaml`；镜像后长度、速度曲线不变，
只翻转 y/航向/曲率/角速度符号。

### `_agg.py`

汇总 pipeline 的 `<tag>_ablation.csv`（硬编码 `delay3`、`bad_wheel925`）：

```bash
python -m play._agg
```

输出每个 variant 的 `mean±std`、最大横向误差、平均航向误差、ms/step、步数、最终 M。

### `_agg2.py`

汇总 `updates_<scenario>.csv`（硬编码 `delay`、`bad_wheel`）：

```bash
python -m play._agg2
```

---

## 6. 指标定义

### 6.1 闭环控制精度

由 `SimulationRunner.state` 逐步记录，取绝对值后统计：

- `mean_lat` / `max_lat`：横向误差均值/最大值；
- `mean_head` / `max_head`：航向误差均值/最大值；
- 部分脚本还记录 `final_lat` / `final_head`；
- 汇总脚本把横向误差换算成 mm，航向误差保持 rad。

### 6.2 时间

- `sim_s`：闭环仿真墙钟时间；
- `init_s`：构造控制器（可能含 GP fit/加载）的时间（部分脚本记录）；
- `ms_per_step = 1000 * sim_s / steps`，不含绘图。

### 6.3 残差预测精度

- 名义预测：视残差为 0，误差 `mean|d_k|`；
- GP 预测：训练后验在 `z_k` 上的均值，误差 `mean|d_k - μ(z_k)|`；
- 改善幅度：`1 - GP误差 / 名义误差`。

### 6.4 纯预测 / toy 指标

- RMSE、MAE、NLL：
  `NLL = mean(0.5 log(2π var) + (y-μ)²/(2 var))`；
- toy 额外统计每次更新的平均墙钟时间（ms/update）。

---

## 7. 配置与场景要点

| 项 | 取值 | 说明 |
| --- | --- | --- |
| `mpc.R` | `diag(0.1, 0.1)` | 脚本强制覆盖；yaml 默认 0.2 |
| `mpc.max_input` | `[1.0, 1.5]` | 线加速度 / 角加速度上限 |
| `sim.delay_window` | 2（delay）/ 1（bad_wheel） | 实际延迟 = `delay_window - 1` 步：2 → 1 步 = 50 ms；要 100 ms 需设 3 |
| `sim.bad_wheel` | `True, wheel_left=0.925` | 论文基线；0.975 偏差较大 |
| `gaussian.input_window` | 3 | 12 维回归量 |
| `gaussian.inducing_data_number` | 40 | 初始诱导点数 |
| `gaussian.add_mu_su` | 在线扩充上限 `10×` | `LinearMPC._should_add_inducing`；`agp` 内部预算 `2×` |
| `gaussian.update_method` | `vfe / bijl / window / agp` | 见 2.3 |
| `gaussian.lambda_` | `1.0` 或 `0.99` | 遗忘因子；闭环 `agp`（滑窗）用 0.99，其余用 1.0 |
| `gaussian.inducing_criterion` | `subspace / variance` | 诱导点触发准则 |
| `gaussian.variance_ratio` | 默认 4.0；`cross_domain` 用 3.5 | 仅 `variance` 准则 |
| `mpc.variance_aware` | `aware_sweep` 中 `lam>0` 时开 | `lambda_var`、`aware_len=40` |
| `sim.add_noise` | 默认 true | 过程噪声按 `Q·dt` 采样；v/w 标准差约 2.2e-3 |

> 旧版 SWEEP 写的“观测噪声 σ=0.01”与当前 `noise_model` 不一致：当前按连续协方差率
> `Q·dt` 采样，`sim_noise` 的 v/w 项为 `1e-4`、`dt=0.05`，标准差约 `2.2e-3`。

---

## 8. 产物路径

| 路径 | 内容 |
| --- | --- |
| `log/record/<tag>.txt` | 名义录制原始数据：`Δv Δω v ω a δ` |
| `log/processed_data/<tag>.txt` | 特征(12)+响应(2)，后接 `2M` 行诱导输入 |
| `log/sweep/<tag>_ablation.csv` | pipeline 的消融结果 |
| `log/sweep/<tag>_params.txt` | 训练超参数（`data=/n=/gp0=/gp1=`） |
| `log/sweep/<tag>.csv` | `sweep_closed_loop` 的追加结果 |
| `log/sweep/updates_<scenario>.csv` | 在线更新规则对比 |
| `log/sweep/<tag>_<scenario>.csv` | 跨域结果 |
| `log/sweep/<tag>_rounds.csv` | 多轮遗忘/反学习结果（默认 `ul_rounds.csv`） |
| `log/sweep/aware_sweep.csv` | 方差感知权重扫描 |
| `log/sweep/aware_<case>.csv` | 跨域/错误先验的方差感知扫描 |
| `log/sweep/residual_<scenario>.csv` | 残差预测精度 |
| `log/sweep/traj/*.npz` | 轨迹、误差、控制、参考路径 |
| `log/sweep/mpc_*.txt` / `upd_*.txt` / `cd_*.txt` / `ul_*.txt` / `aws_*.txt` | 各实验的控制器日志 |
| `log/save_*` | GP 模型缓存（在线更新/多轮实验用） |
| `<figure-dir>/*.pdf` / `*.png` | 论文插图 |

---

## 9. 注意事项与已知差异

1. **`pipeline_sweep` 的 `bad_wheel` 默认 η_L 是 0.975**；论文基线是 0.925，必须
   显式 `--wheel-left 0.925`。
2. **`sweep_closed_loop` 追加 CSV**：同一 `--tag` 重跑会重复行；需要干净结果时先删旧 CSV。
3. **`pipeline_sweep` / `compare_updates` / `aware_*` 覆盖 CSV**（`w` 模式），不要并行写同一路径。
4. **`compare_updates` 实际是 7 个 variant**（`VARIANTS` 为准）。
5. **`aware_sweep` 的 docstring 候选 λ 已过时**；实际 `LAMBDAS=(0,0.05,0.1,0.25,0.5)`。
6. **`replot_rounds` 硬编码绝对路径**（CSV 与输出目录）；换机器必须改。
7. **`probe_*` 依赖已有日志/参数文件**，见第 4 节；数据/模型更新后检查硬编码路径。
8. **`probe_wheel` 的 GP 参数是旧常量**；它主要用 `gpr_method=-1`，GP 参数只影响加载。
9. **`make_figures` 依赖 `dump_trajectories` 的 npz**，顺序不能反。
10. **`toy_benchmark` 的 `agp` 在 `fit` 时用 `lambda_=0.99`**，其余规则用 1.0。
11. **Seeds**：脚本用 `np.random.seed(seed)`；`pipeline_sweep` 的录制固定 seed=0。
12. **训练特征与在线特征顺序必须一致**：训练用 `get_pre_processed_data`（newest-first），
    控制器日志的 `GPR Input` 也是同一顺序。
13. **扩充统一走 `add_new_inducing`（全量增量），不再用 `add_new_inducing_quick`**。
    quick 版本只维护 `mu/Su`，会把 `cholesky_valid` 置为 `False`；滑窗规则随后就需要
    Cholesky 状态。控制器在 `window` 分支保留了 `sync_cholesky()` 兜底（仅在状态确实失效时
    触发），所以手动调用 quick 也不会崩。全量增量每步只有几条样本触发，代价可忽略。
14. **不加删点**：剪枝需要整模型 `fit()` 重拟合，超出控制周期预算。上限为
    `3 × inducing_data_number = 120`；默认超参数下判据几乎每步触发，`*_add` arm 一律
    顶到 120，因此**耗时由上限决定**：`agp_add` 约 37–52 ms/步，`bijl_add` 约 19–24 ms/步，
    `osvgp_add` 约 16–34 ms/步。历史上限曾设为 `10 ×`（400），`agp_add` 会到 79–98 ms/步，
    且精度反而更差（冗余点稀释后验）。
15. **`rule_rounds` 的有/无噪声两组各自重新训练**，不是同一个初始模型；
    跨噪声档直接比较“同一条 arm”时要把这一点考虑进去。
16. **`update()` / `update_batch()` / `update_mu_su_bijl()` 不再调用 `update_L()`**：
    这三个递推只用 `Luu/mu/Su`，从不读 `L`，而 `update_L()` 会重建
    `K = I + W D⁻¹ Wᵀ`（O(M²N)）并做 Cholesky。现在 `L` 由真正需要它的路径
    （`predict_cholesky`、`save_model`、`update_mu_su(from_scratch=True)`）按需重建，
    数值结果逐位不变（toy benchmark 复跑对比确认），但每步代价降到 O(M²)。
