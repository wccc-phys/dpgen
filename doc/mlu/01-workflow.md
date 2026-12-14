# MLU-DPGEN 工作流全细节文档

分支 `scout`（2026-11-24 由 `mlu` 改名；基于 wccc-phys/dpgen master `0b9acec`）。本文档是磁性 Fe DP+U 势主动学习工作流的唯一权威参考，覆盖数据约定、各阶段逻辑、全部新增参数、逐代 U_init 演变、机器配置与迁移清单。

## 1. 工作流总览

```
┌─ 第 0 步：相区定义 ────────────────────────────────────────────┐
│ regions.json：相(bcc/fcc/hcp/liq…) × T/P 区间 × 磁性标注        │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
┌─ 初始数据 ─────────────────────────────────────────────────────┐
│ dpgen mlu uinit      pw.x+hp.x 在 (T,P) 点的 U 自洽循环 → u_tp   │
│ (提交集群, 跑完收集)  dpgen mlu uinit-collect → uinit/u_tp.json   │
│ dpgen mlu aimd       每相区×T×P 生成 pw.x MD 粗采样任务           │
│ dpgen mlu pick       pymatgen MSD 振幅加权选帧 → 未标定初始集     │
│ (初始集送入 dpgen run 的 02.fp 标定链，磁性帧逐帧 HP 重算 U)      │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
┌─ dpgen run 迭代循环（每代 9 任务）──────────────────────────────┐
│ 00.train   委员会 DP+U（异构模板可）+ MLU 双轨（有 uparam 起）   │
│ 01.model_devi  LAMMPS 全相区探索（npt-x/y/z、mlu_model 预测 U，  │
│                 偏差仅记录不筛选）                                │
│ [make_fp]  scout_select 按原子数分组两步筛选 − 已标定 → 候选        │
│ 02.fp      pwscf MLU 链：磁性=scf→hp→scf_new，非磁性=scf          │
│ [post_fp]  直写 npy：fparam/aparam/uparam                        │
└──────────────┬─────────────────────────────────────────────────┘
               ▼
   dpgen collect --mlu   汇总全部数据（f/a/uparam 完整保留+去重）
```

## 2. 数据约定（全链不变）

| 文件 | 形状 | 含义 | 写入处 | 消费处 |
|---|---|---|---|---|
| `fparam.npy` | (n,1) | 帧温度 K | post_fp（job.json ele_temp）/ `dpgen mlu pick` | DP+U 拟合输入、MLU 输入、QE degauss=T×6.3336e-6 Ry |
| `aparam.npy` | (n,natoms,1) | 原子温度 K（use_ele_temp=2） | post_fp | DP+U 拟合输入 |
| `uparam.npy` | (n,1) 帧模式 / (n,natoms) 原子模式 | Hubbard U eV | HP 链标定输出 | DP+U 拟合输入；**MLU 的标签** |
| `virial.npy` | (n,9) | eV（W=−σV） | 标定输出 | 训练 |

- **dpdata 全程不接触这三个文件**：scout_select.load_system / post_fp_pwscf_mlu / collect --mlu 均为 npy 直读直写。
- 磁性标注：`magnetic_sys_idx`（sys_configs 索引列表，支持 `"0..3"` 区间）。fp 任务目录名 `task.SYS.NNNNNN`、探索任务 `task.SYS.NNN` 的 SYS 即来源相索引；初始数据系统按目录名推断（含 bcc/hcp/fcc/mag 关键词视为磁性，可用 `magnetic_init_sys` 显式覆盖）。
- 赝势/ecut/kspacing 全链一致（示例：`Fe.pbe-szn-kjpaw_psl.1.0.0.UPF`、ecutwfc=80/ecutrho=400、kspacing 由 `qe_hp.compute_kmesh`）。

## 3. 逐代 U_init 演变（磁性帧标定的种子）

| 代 | U_init 来源 | 说明 |
|---|---|---|
| 第 0 代（无 MLU） | `fp_hubbard.u_init_source="auto"`：u_tp 表（`dpgen mlu uinit` 产物，最近 T/P 匹配）> 常数 `u_init`（默认 1.0 eV） | AIMD 磁性相的 HUBBARD 卡同样用 u_tp 最近值 |
| ≥ 出现 MLU 模型起 | MLU 预测（`00.train/mlu_model*`，DeepEval 调用，帧模式给标量、原子模式给每原子） | `_resolve_u_init` 优先级：mlu > u_tp > const；`u_init_source` 可强制 `"mlu"/"tp"/"const"` |

HP 链随后重算精确 U——U_init 只影响收敛速度，不影响最终标签。

## 4. 各阶段细节

### 4.1 初始管线（`dpgen mlu` 子命令）

- **`uinit PARAM [MACHINE]`**：每 (T,P) 点一个任务 `uinit/T****K_P****bar/`，远程 `uinit_loop.py` 迭代 scf(U)→hp→U_new 直到 |ΔU|<tol（默认 0.02 eV，max_iter 5）。NPT（P>0）通过在 &CONTROL 注入 `cell_dynamics='pr'`/`press`/`cell_dofree='all'`。`run.sh` 由机器命令驱动（默认 pw.x/hp.x，可用 fp_pw_command/fp_hp_command 覆盖）。
- **`uinit-collect PARAM`**：汇总 `u_result.json` → `uinit/u_tp.json`（即 fp_hubbard.u_tp 的直接输入）。
- **`aimd PARAM [MACHINE]`**：`aimd/<region>/T****K_P****bar/` 生成 `calculation='md'` 输入：NVT（nose-hoover/langevin）或 NPT（PR cell dynamics）；磁性相 nspin=2+starting_magnetization+HUBBARD(u_tp 最近值)；dt 由 fs→a.u. 换算（1 fs ≈ 20.67 a.u.）。
- **`pick PARAM`**：ASE espresso-out 读取 pw.x MD 轨迹 → pymatgen Structure → 分数坐标最小镜像去卷绕 MSD；振幅 A=后 1/4 段 sqrt(MSD)；每轨迹选帧数 ∝ A（总预算 budget，保底 1），帧内均匀间隔（跳过 skip 步平衡段）；输出 `init_data/<region>.T.P/set.000/{box,coord,fparam}.npy` + `manifest.json`（含每轨迹振幅/磁性/T/P，供后续标定路由）。

### 4.2 训练（00.train）

- **委员会**：`default_training_param` 为 dict 时所有成员共享（各自动随机种子）；为 list 时每个成员独立模板（**描述子可异构**，长度必须 = numb_models）。
- **MLU 双轨**：设 `mlu_training_param`（fitting_net.type="mlu"，loss.type="mlu"，intensive:null 自动探测帧/原子模式）→ 每代在 `00.train/mlu/` 用携带 uparam.npy 的训练系统子集重训 MLU；post_train 把冻结模型暴露为 **`00.train/mlu_model*`**（绝不能叫 graph.* —— 探索阶段按 graph* 收集委员会能量模型）。空迭代/跳训时 copy_model 继承上一代 MLU。

### 4.3 探索（01.model_devi）

- 新系综 **npt-x / npt-y / npt-z**：`fix npt temp ... x|y|z ${PRES} ${PRES} ${TAU_P}` 单轴压缩。
- U 注入（互斥二选一）：
  - `mlu_model`（推荐，"auto"= 最新冻结 MLU）：`pair_style deepmd <graphs> ... mlu_model ../mlu_model.pth` 每步预测 U；模型文件由 make_model_devi 链接进 01.model_devi/。
  - `lmp_uparam`：常数帧 U（`uparam <U>` 关键字）。
  - 两者均可在 jdata 全局或 model_devi_jobs 逐代覆盖；fparam/aparam 温度沿用 use_ele_temp 1/2。
  - **需要 deepmd-kit fork 编译的 LAMMPS**（上游 lmp 无这些关键字）。
- 步数逐代调度：model_devi_jobs 每项的 `nsteps`（首代可短）。
- **模型偏差只记录不筛选**（你的第 4 点决策）：model_devi.out 照常生成。
- **物理量随帧落盘**（`scout_select.physical` 开启时，默认开启）：每帧 dump 多三列 `v_th_pe`（整帧势能，eV）、`v_th_temp`（K）、`v_th_press`（bar），同一帧的每个原子行重复同一个值；力分量 `fx fy fz` 原本就在。LAMMPS 的 `dump custom` 只接受 atom-style 变量，所以每个量先定义 equal-style 变量 `eq_<量>` 取 thermo 关键字，再包一层 atom-style 变量 `th_<量>`。实测（本机 30 Sep 2026 版 LAMMPS，npt / npt-a / npt-a+npt-x / nvt / nve）：三列与日志的 thermo 行逐帧一致（打印精度内差为零）；坐标和力的动力学不变（GPU 运行本身末位不可复现：两种输入之间的差异与同一输入重复 5 次之间的差异同量级）。没有 `scout_select`、或关闭物理量覆盖时，输入与以前逐字节相同。
- **崩溃容忍**（`scout_select.tolerate_crashes`，默认开启）：LAMMPS 以 ERROR 行结束的任务算作完成，保留它已经 dump 的帧和带报错的日志。不这样做的后果：势函数造成的崩溃（丢原子等）每次重试都会复现，一次重试失败就把整批作业（`model_devi_group_size`，本项目 200 个任务）标成失败，重试 3 次后工作流停机，而这批作业里其它任务的输出不会下载。没有 ERROR 行的失败（节点、显卡、超时）照旧算失败，由 dpdispatcher 重试。

### 4.4 筛选（make_fp → scout_select）

注意命名：mlu 专指 +U 工作流（dpgen/mlu、mlu_model、qe_hp），筛选模块统一叫 scout_*。`jdata["scout_select"]` 存在时取代 trust-level：
1. **按原子数分组合并**：能合并的帧（原子数一致、磁性标记一致）放进同一组一起筛选，不逐体系处理。组内同时有已标定参考帧（init_data + 历代 02.fp/data.*）和本代探索帧；探索轨迹开头 `model_devi_skip` 步以内的帧不参与筛选（两段式系综 `npt/npt-a/npt-t + npt-x/y/z` 的第一段就是这么多步）。
2. 特征：`feature: soap`（默认，dscribe SOAP，按 type_map 顺序映射元素，缓存在 run 目录的 `soap_cache/`；每轮标定结束后只留下被标定的帧的特征，见第 8 条）或 `feature: dp`（每个冻结模型的 DeepPot.eval_descriptor，f/aparam/uparam 透传，多模型取并集）。
3. **第一步（`outside-*` 方法）**：剔除落在参考数据之内的新帧。新帧到最近参考帧的距离不超过该参考帧到自身最近邻距离的 `outside_ratio` 倍即为“在内”，这一步同样在整组上做。
4. **第二步（选代表）**：`*-representative` 在组内搜索通过阈值的最小比例：档位依次是 1%、20%、40%、60%、80%（80% 也不过时再试 100%），相邻两档一过一不过，就把这两档之间四等分，三个分点从小到大试，过与不过落在哪个更小的区间就继续四等分，直到区间宽度小于 convergence_tolerance%（默认 1%）；1% 就通过时转到 0.1%–1%：先试 0.1%（下限），不过再在这个区间里同样四分搜索，直到宽度小于 0.1%。结果取试过的通过阈值的最小比例，全部不过则整池保留。指标有两套定义，由 `scout_select.metrics` 选择：`legacy`（默认，首版定义，保持不变）——凸包覆盖是“选中的帧落在全池 PC1-PC2 凸包内的比例”、网格 10×10、JS 散度比较 20×20 直方图；`scout`——SCOUT 的定义：凸包覆盖是“选中帧的凸包盖住的池帧比例”、网格每轴格数随全池帧数自适应（Sturges 规则 max(10, ⌈1+log₂(全池帧数)⌉)，20 万帧约 19×19）、KDE JS 散度（0–1；全池和选中集用同一个带宽，取选中集帧数的 Scott 带宽与评估网格格距中的较大者，所以与池同分布的选中集散度接近 0，不随两边数量而有本底），在解释 ≥60% 方差的主成分里计算（PC1-PC2，否则 PC1-PC3）。`*-kmeans` 取固定数量（`n_clusters`，默认 fp_task_max，按各组帧数比例分配）的 KMeans 代表，不用指标。`*-representative` 默认每次尝试是 PC 平面上的普通 KMeans（SCOUT 的搜索，每个簇取最靠近中心的帧），这种取法对物理量有偏（可能漏掉某些 (T, P) 条件或能量、力分布的一端）。`representative_strata: true`（默认关）时每次尝试先按（能量、力、温度、压强）分层、层内取 KMeans 代表（与 kmeans 方法相同），几百到一两千帧就能满足全部阈值，数量仍由阈值搜索决定。选出的候选多于 `fp_task_max` 时，合并作业在这些候选里再选 `fp_task_max` 个（`budget_select`）：每个被占据的网格格先取 1 帧（装不下所有格子时池帧多的格子优先），每个 (T, P) 条件再取 1 帧（取离该条件中心最近的候选；装不下时池帧多的条件优先），再取候选凸包的全部顶点，其余名额按"网格格 × 物理层"分层、层内随机做系统抽样；选完用同一套指标对全池评估，`scout.log` 和 `dpgen.log` 各记一行，报告的每组多一项 `budget`（from / to / metrics），顶层记 `n_truncated_from`。凸包顶点是池里的稀有构型，全取会让分布的两端略偏，这是凸包覆盖度的代价。dpgen 进程里的等间隔截断只在候选仍多于 `fp_task_max` 时才起作用。全部使用精确 PCA 与单线程 KMeans，结果不随线程数或特征列顺序变化。
5. 与已标定帧结构指纹（box+coord, 1e-6）相同的新帧一律丢弃；候选生成标准 fp 任务目录（conf.dump/job.json/POSCAR），任何 fp_style 可用。筛选留在迭代里的只有两个文件：`01.model_devi/scout_select/report.json` 和 `candidates.json`（每个候选来自哪条轨迹的哪一帧、对应哪个 fp 任务）；`02.fp` 里只有 `task.<体系>.<序号>`，序号按新选出的构型从 0 起。
6. **物理量覆盖**（`scout_select.physical`，默认开启；`false` 即回到加入之前的选择）：选中的帧除了覆盖结构，还要覆盖探索记录的物理量——每帧的模型势能（eV/atom）、平均力范数（eV/Å），以及探索的 (T, P) 条件。**以 dump 为准**：三列与力分量都从轨迹文件读；加入这些列之前 dump 的旧轨迹回退到 LAMMPS 日志的 thermo 行。
   - `*-representative`：`energy_wasserstein`（默认 0.12）、`force_wasserstein`（0.25）两个上界和 `pt_coverage`（默认 1.0）一个下界进入收敛搜索。前两个是选中集与池的 Wasserstein 距离（能量除以池的极差，力除以池的均值）。`pt_coverage` 是选中集覆盖的 (T, P) 条件占比：一个条件 = 探索任务的 (temps, press) 目标（job.json；K、bar），所有同一对目标的任务的帧算同一个条件，只跑了一个量的任务（NVT 没有压强）按那个量算；温度和压强合起来判，而不是分成两个边缘分布——选中集可以在温度和压强上各自都和池一模一样却漏掉整块 (T, P) 组合。默认 1.0 要求池里每个条件至少有一帧；设小一点允许漏掉一部分条件。没有目标条件的任务不计入，全都没有时这个指标不出现。候选超过 `fp_task_max` 时 `budget_select` 每个条件保留 1 帧。
   - `*-kmeans`：池先在标准化后的（能量、力、温度、压强）上 KMeans 分 `physical_strata` 层（默认 30），名额按层大小分配，层内在 PC1-PC2 平面上取 KMeans 代表。30 层仍是最平衡的：网格覆盖 0.861；60/120/240 层时网格覆盖降到 0.84/0.80/0.78。报告里的指标照旧评估。
   - 缺某个量的任务不参与该量的判断（报告里的 `n_physical` 是参与判断的量的个数）。
7. **势函数不足时的识别与处理**（同一开关下）：
   - **帧级准入**（不进池，不会成为候选）：坐标、盒、能量、力、温度、压强含非有限值的帧；设了 `max_force`（eV/Å）时原子受力超过它的帧；设了 `min_distance`（Å）时有两个原子比它更近的帧。两个界限默认都是 0（不设），由项目按体系定：本项目 3000 K、250 GPa 下最大原子力 29 eV/Å、最近原子间距 1.29 Å，所以 100 eV/Å 和 1.0 Å 不会碰到任何正常帧；含氢体系的键长在 1 Å 左右，不能照搬。
   - **轨迹级报告**（只报告，帧留在池里）：`incomplete`（没跑到最后一步）、`error`（LAMMPS 日志里的 ERROR 行）、`temperature`（中位温度偏离目标超过 `runaway_temperature` 倍，默认 1.5）、`pressure`（平均压强偏离目标超过 `pressure_offset`，默认 0.2，目标不足 10 GPa 的按 10 GPa 算）、`energy_jump`（相邻两帧能量跳变超过 `energy_jump` eV/atom，默认 1.0）、`transformed`（末帧离开首帧超过 `transform_ratio` 个热振动半径，默认 8），以及一帧都没有的任务（`without_frames`）。都写在报告的 `anomalies` 里，候选帧带上所属轨迹的 `flags`。默认值下本项目 990 条轨迹里：中位温度都在目标的 0.91–1.11 倍之间、最大能量跳变 0.24 eV/atom，所以没有 `temperature` 和 `energy_jump`；45 条（4.5%）被标为 `pressure`（平均压强偏离目标最多 47 GPa），10 条（1%）被标为 `transformed`；5000 个候选里有 295 个来自这些轨迹。
8. 提交方式：`scout_select_submit`（默认 true）把筛选提交为 Slurm 作业，`false` 则在 dpgen 进程内直接跑。SOAP 特征按 `scout_select_parallel` 自动分片，默认约 150 条轨迹一片、最多 6 片，之后再提交一个合并作业在缓存上做选择。合并作业里，轨迹的加载和帧的越界检查按轨迹分到多个进程上（作业有几个 CPU 就几个），结果与逐个处理相同；分片命中缓存时只读块旁的 key 文件，不读特征块。**筛选的作业和作业输出都在 `temp/scout/` 下**（`machine.json` 里 `scout` 段的 `remote_root`）：工作目录 `temp/scout/iter.000000.<时间戳>/` 放提交脚本、worker 日志、`slurm-<作业号>.out` 和中间文件。描述子（特征）缓存不进 temp：它在 run 目录的 `soap_cache/`，筛选作业都读它。每轮标定结束（post_fp）后清理一次（`scout_select.cache`，默认 `labeled`）：探索轨迹的块只留下被拿去标定的帧（块旁的 `.key` 文件记着留的是哪几帧），一帧都没被选中的轨迹的块删掉；初始数据和历代 `02.fp/data.*` 的块保留，每轮筛选都要读。之后要重做这一轮的筛选，被清掉的特征会重算；`cache: "all"` 保留全部。运行目录和 `iter.00*` 里不留筛选的工作文件，`iter.00*` 下只有 `00`、`01`、`02`。**日志**：`dpgen.log` 只记摘要（工作目录、各作业完成、选出多少候选、异常条数），逐次阈值搜索的指标（每个值后面是它要满足的界限，如 `'grid_coverage': 0.68 ≥ 0.7`、`'kde_js': 0.016 ≤ 0.3`）、每个池的计数、每条被标记的轨迹写进单独的 `scout.log`（环境变量 `SCOUT_LOG` 可改路径）。**机器配置**：作业用 `machine.json` 的 `scout` 段（队列、CPU/GPU；`command` 整条作为筛选作业的环境，不带可执行程序）；没有 `scout` 段时沿用 `model_devi` 段及其命令里的环境加载行。

### 4.5 标定（02.fp，fp_style=pwscf + fp_hubbard）

- 非磁性：单步 scf（nspin_nm，degauss=帧温度）。
- 磁性：`run.sh` 链 pw.x scf(U_init)→`mlu_frame.py check-scf`→hp.x→`mlu_frame.py gen-scf-new`→pw.x scf_new→check；全部输出汇集到 `output`，成功标志 `CHAIN_DONE`（失败 `CHAIN_FAILED`；逐帧跳过用 if 块，无 mlu_model 的 continue bug）。
- 远程依赖：python3+numpy（`mlu_frame.py` 随迭代投递，自包含）。
- post_fp_pwscf_mlu：几何取自 pw.scf.in（含 Fe1..FeN 赝物种合并回元素），能量/力/应力取 scf_new.out（非磁性取 scf.out），U 取 pw.Hubbard_parameters.dat；CHAIN_DONE+最终收敛才收帧；直写 npy（fparam/aparam/uparam）。
- uparam 模式：`fp_hubbard.uparam_mode`="frame"（(n,1) 平均）或 "atomic"（(n,natoms) 每原子，QE 侧走赝物种布局）。
- `fp_params`：截断能写 `ecut`（别名 `ecutwfc`）、`ecutrho`（可选，默认 400 Ry）、`ediff`（别名 `conv_thr`），三条链读同一组键；`kspacing` 生效。`smearing`/`sigma` 在 +U 链里不读（展宽固定 Fermi-Dirac，degauss 由每帧温度决定），可以不写，参数检查时自动补上。
- **进度文件**（任何 fp_style；`fp_progress`，默认 true）：每个标定任务开始时登记自己是所属作业正在跑的任务，结束时记下退出码，所有作业共写 fp 段 `remote_root` 下的 `fp_progress.txt`：已完成的任务数、以非零退出码结束的任务、每个作业正在跑的 `task.*` 和它已完成的数目。登记失败不影响任务，任务的退出码就是 fp 程序的退出码。

### 4.6 汇总（dpgen collect --mlu）

按系统索引（相分组不丢）合并 init + 全部迭代，f/a/uparam 逐帧保留，跨贡献者指纹去重（--no-dedup 关闭），set_size 分片，输出 `collect_report.json`。贡献者参数不一致（一个有一个没有）或 natoms 不同 → 明确报错拒绝合并。

## 5. 参数速查（新增部分）

### param.json（run）
| 键 | 位置 | 默认 | 说明 |
|---|---|---|---|
| `magnetic_sys_idx` | 顶层 | [] | 磁性相的 sys_configs 索引（支持 "0..3"） |
| `mlu_training_param` | 顶层 | 无 | MLU 模板（fitting type=mlu） |
| `lmp_uparam` / `mlu_model` | model_devi 或逐 job | 无 | 探索 U 源（互斥；mlu_model 支持 "auto"） |
| `scout_select` | 顶层 | 无 | SCOUT 筛选配置（method/feature/select/n_clusters/outside_ratio/tolerance/seed/阈值平铺键） |
| `scout_select`（物理量覆盖） | 顶层 | 见说明 | `physical`（true）；阈值 `energy_wasserstein` 0.12、`force_wasserstein` 0.25、`pt_coverage` 1.0；`physical_strata` 30 |
| `scout_select`（异常） | 顶层 | 见说明 | 准入界限 `max_force` 0、`min_distance` 0（不设）；报告阈值 `runaway_temperature` 1.5、`pressure_offset` 0.2、`energy_jump` 1.0、`transform_ratio` 8；`tolerate_crashes` true |
| `scout_select`（搜索） | 顶层 | 见说明 | `representative_strata` false：representative 类方法的阈值搜索是否按物理量分层取帧；`cache` "labeled"：每轮标定后特征缓存只留被标定的帧（"all" 保留全部） |
| `scout_select`（指标） | 顶层 | 见说明 | `grid_weighting` "none"：`metrics: "scout"` 的网格覆盖度怎么给格子计权——"none" 每个被占据的格子记 1（原定义，默认不变）；"frames" 按格子里的池内帧数计权，覆盖度 = 落在"有选中帧的格子"里的帧占全池的比例（2026-11-27 加入） |
| `fp_progress` | 顶层 | true | 标定作业写进度文件：fp 段 `remote_root` 下的 `fp_progress.txt` |
| `scout_select`（提交） | 顶层 | 见说明 | `scout_select_submit` true（提交 Slurm 作业）、`scout_select_parallel` 0（自动分片）、`scout_select_timeout` 86400 秒 |
| `fp_hubbard` | fp 段 | 无 | element/manifold/u_init/u_init_source/u_tp/uparam_mode/nspin*/starting_mag/nq*/aparam_uniform_fallback |
| `magnetic_init_sys` | 顶层 | [] | 初始数据系统名列表（磁性显式标注） |

### machine.json（fp 段新增）
| 键 | 默认 | 说明 |
|---|---|---|
| `fp_command` | — | MLU 模式下设为 `bash run.sh` |
| `fp_pw_command` | "pw.x" | run.sh 内 pw.x 命令（含 mpirun/-nk 等） |
| `fp_hp_command` | "hp.x" | run.sh 内 hp.x 命令 |
| `max_node` | 无 | 任一阶段（train / model_devi / scout / fp）的 resources 里可以用 `max_node` 代替 `group_size`，两者不能同时写：这一阶段的任务平均分到最多这么多个作业上，每个作业一个节点（最后一个作业拿余数）；筛选阶段是轨迹平均分到最多这么多个特征分片作业。不写时仍是 `group_size`（每个作业固定任务数）。 |

筛选作业另有一段 `scout`（与 train / model_devi / fp 同样的 machine / resources / command 结构）：`command` 是筛选作业的环境（不带可执行程序），`remote_root` 是它们的工作目录（默认 `<run>/temp/scout/`）。没有这一段时筛选作业用 `model_devi` 段。

## 6. 迁移到计算平台的待办清单

容器内已完成代码+单元/集成测试（无重计算）。迁移后需按序验证：

1. **环境**：clone 本 fork（scout 分支）+ `/personal/deepmd-kit` fork；`pip install -e` 到同一 venv + scikit-learn/scipy/matplotlib/pymatgen/ase；改 deepmd-kit 源后必须重装（venv 里是快照安装）。
2. **LAMMPS 编译**：用 deepmd-kit fork 的 `.devcontainer/build_cxx_mlu.sh`（含 uparam/mlu_model 关键字与 compute deepmd/u），spike 验证多模型 model_devi + mlu_model 同用。
3. **uinit 冒烟**：选 1 个 (T,P) 点跑通自洽循环，核对 u_tp.json 数值量级（Fe ~3–4 eV）。
4. **AIMD 冒烟**：1 相区短 MD（~100 步）验证 `dpgen mlu pick` 全链（espresso-out 解析→MSD→选帧）。
5. **标定链冒烟**：2 帧（磁性+非磁性）过 run.sh 链，核对 uparam 与 mlu_model 参考值（mlu_model datasets 有历史数据可回归）。
6. **端到端小 run**：2 相区（bcc 磁性+liq 非磁性）× 2 迭代 × fp_task_max≤10，全 9 任务+collect --mlu。
7. **回归基线**：在同一数据、同一组选中帧上对比 scout_select 与 test0 的 scout.metrics（`compare_scout_metrics.py`）——`metrics: "scout"` 的凸包覆盖与 KDE JS 与原版逐值一致（二维、三维参考及 Mg-Ca-Si-O 真实探索池）；网格覆盖按本项目要求改为随全池帧数自适应，不与原版的固定 20×20 比较。

## 7. 与上游/参考实现的差异备忘

- `npt-x/y/z` 只加了经典 MD 分支；PIMD 分支沿用上游白名单（会拒绝）。两段式系综 `<npt|npt-a|npt-t>+<npt-x|npt-y|npt-z>` 同样只在经典 MD 分支。
- 筛选指标：默认的 `metrics: "legacy"` 是 dpgen 首版定义，保持不变（其中凸包覆盖是“选中帧落入全池凸包的比例”，恒为 1，对选中集大小没有区分力）；`metrics: "scout"` 是 SCOUT 的定义（2026-11-24 加入，显式开启）。`grid_weighting: "frames"`（2026-11-27 加入，默认 "none"）让 scout 口径的网格覆盖度按格子里的帧数计权：少数离群帧独占的格子不再和装着大半池子的格子一样重。
- 探索输入：`scout_select` 开启物理量覆盖时，LAMMPS 输入多 6 行变量定义、dump 行多 3 列（见 4.3）；任务命令在 LAMMPS 以 ERROR 行结束时返回 0（`tolerate_crashes`）。其余 param 的输入与命令不变。
- 筛选报告多了 `anomalies`；选中的候选多一个 `flags`（只在所属轨迹有异常时出现）。`physical: false` 时两者都没有，选择与加入物理量覆盖之前逐位相同。
- `use_ele_temp` 文档已放开 vasp-only 限制（pwscf MLU 链同样消费）。
- scout_select 的 `_infer_magnetic_from_name` 是初始系统名的兜底推断，正式相区请用 `magnetic_init_sys` 显式标注。
