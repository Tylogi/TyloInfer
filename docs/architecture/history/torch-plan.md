# Torch 参考计算迁移与宏清理计划

本文记录 `refactor/arch` 分支提出的 Torch 数值验证迁移方案。路径、宏和验收状态对应当时的分支。[数值验证设计](https://github.com/Tylogi/TyloInfer/blob/c08070061be61dd4c0ff8fe5a6e02d0e2512569a/docs/architecture.md#numerical-correctness-verification) · [迁移计划的延期事项](https://github.com/Tylogi/TyloInfer/blob/c08070061be61dd4c0ff8fe5a6e02d0e2512569a/docs/plan.md#deferred-scope)

**阶段一只读盘点已完成。从阶段二开始：先按原行为迁移参考计算，再迁移原生工具和构建关系；
替代能力通过验收后，最后删除旧接口、旧 Torch 引擎路径和 `TYLOINFER_NATIVE_CUDA`。严格按此顺序推进。**

迁移保持原有公式、数据类型、运算顺序、输入输出含义和误差标准。原来使用 Torch 的继续使用 Torch，原来共用项目 CUDA
计算的检查能力先保留。补充独立参考单独列项、单独审阅，不在搬迁中更换算法，也不把共用代码的比较记为独立数值验证。
不要求 Torch 完整实现新 Engine 的调度、显存管理和全部 State 契约。

本轮范围为 CUDA 及其必要公共代码。HIP/Metal 的源码适配、编译、运行和兼容性验收独立延期，不作为 CUDA 迁移或删除的前置条件。
公共接口调整对它们的影响需要记录，但不为等待后端适配保留旧接口、兼容层或源码副本。

原计划的测试实现和运行验收当时仍待恢复。

## 2. 按原行为迁移参考计算

1. **整理已有参考计算。** 在 `tests/numerics/` 归拢独立参考生成、固定案例、结果比较和报告。先提取已有 RMSNorm
   参考作为最小案例，再按实际保留范围迁移其他算子、计算块和模型参考，不重新实现全部模型。
   复用 `tests/test_tq_cuda.py`、`tests/test_kernels_cuda.py`、`tests/test_kernels_ops.py`、`tests/test_cuda_flash_next.py`、
   Nemotron 文本/视觉参考和 `csrc/tests/make_cpu_quant_fixtures.py` 中已有的公式、输入来源和标准；
   只调整文件归属及必要的调用衔接，保持原计算行为。
2. **统一案例和结果。** 复用 JSON 元数据与连续二进制张量文件，固定实际输入、权重内容标识、计算配置、观测点和误差标准。
   模型案例同时固定 token、位置、mask、初始状态及多模态预处理结果。保留 shape、数据类型、原布局语义和输出精度，
   记录生成来源、框架/模型版本和执行配置；不能只保留随机种子，也不能用有损概率格式替代精确张量结果。
   本次离线数值验证的案例读取、结果对齐、误差判定和报告集中在 `tests/numerics/`；离线验证流程统一调用，
   原生工具按约定接收计算输入并导出结果，不重复实现这些判据，生产引擎不反向依赖验证模块。
3. **单独补齐独立参考。** 已有检查若调用同一段原生计算，迁移时继续保留，并明确它只能检查实现间的一致性。
   需要独立验证的部分另用 PyTorch 运算、上游模型或独立 CPU 公式补充，不调用被验证的算子、内核或同一解码实现生成期望值。
   新增参考不直接替换旧基线；量化计算正确性与量化后的模型质量分别判断。
4. **隔离新增参考依赖。** 独立参考程序不依赖旧 Engine；新增参考的 Torch 依赖仅属于参考生成环境。
   固定结果的读取、比较和报告不导入 Torch。原生推理库和可执行程序不依赖 LibTorch，Python JIT/反向计算原有的真实
   Torch 依赖继续保留，不因删除参考引擎而一起移除。

Qwen35/Gemma4 模型参考保留原始 HF 权重和既有支持范围。现有 CUDA reference 不支持的 Gemma4 shared KV、逐层 embedding
继续明确拒绝。WT2 质量基线及 `_logit3_` 输出保持原用途；新增无损参考使用独立的案例和结果契约。

最低验证范围如下。表中点名的既有测试函数保留其全部原参数组合、输入精度和判据；它们提供参考来源，不代表本轮已运行或通过。
默认配置为 `TYLOINFER_ENABLE_MFQ_COMPAT=OFF`，必须覆盖 TQ；MFQ 仅在显式开启兼容开关并使用既有兼容入口时验证，
不改变默认格式，也不让 TQ 容器接受旧格式。验证范围限于本轮受影响的 CUDA 能力，不扩展成所有模型重新实现。

| 受影响能力 | 验证类别 | 参考来源 | 最低案例与原判据 | 对应可删除项 |
| --- | --- | --- | --- | --- |
| 基础计算入口 | 独立数值 | 既有 PyTorch RMSNorm 公式 | `tests/test_kernels_cuda.py::test_rms_norm_cuda`，atol=rtol=1e-5；其余被迁移的基础算子逐项继承原案例 | 对应旧 Torch 数值分支与适配入口；不能以此一个样板删除全部参考路径 |
| 默认 TQ 投影、缩放与尾部 | 同一编码权重的独立计算 | `tyloinfer/formats/tq.py::TQTensor.dequantize` 的 CPU 解码，再用 Torch 矩阵运算；固定同一 packed payload | `tests/test_tq_cuda.py` 的 `test_gemv`、`test_row_scale_boundaries`、`test_float_prefill_exact_source_precision_and_bounded_workspace`；GEMV 原相对 RMS 阈值 FP16 为 0.001、其余为 0.01，其他案例沿用各自原阈值 | 调用 TQ 的旧投影接口、类型分支及装配依赖；保留 TQ 内核 |
| 默认 TQ 的 Q8 输入计算 | 同一编码权重及输入舍入语义的独立计算 | 同文件 `q8_reference`，CPU 解码权重加 Torch 输入量化/矩阵公式 | `test_q8_projection_reference_guards_and_changed_graph`、`test_q8_parallel_mixed_scales_and_changed_graph`；原相对 RMS 小于 0.001，保护区和变更输入语义保持 | 对应上层旧投影/并行调用分支；不删除 Q8 能力 |
| 默认 TQ 的组合与行选择 | 独立数值及执行一致性分别验收 | 同一 packed weights 的 CPU 解码、Torch FFN/行选择/专家计算；Graph 对照另列一致性 | 同文件 `test_ffn_graph`、`test_embedding_row_views_replay_mixed_tables`、`test_routed_view_tables_reuse_graph_with_new_expert_ids`；FFN 输出相对 RMS 小于 0.015、embedding 精确相等、routed 沿原 dtype 阈值；Graph 不替代独立参考 | 对应旧 FFN、embedding、专家接口及状态/Graph 消费者；保留共享内核与原功能 |
| 默认 TQ 的格式边界 | 格式与加载行为 | 固定 TQ/TQExpert 编码及既有容器检查 | `tests/test_tq_inference_formats.py` 中既有案例全部保留：字节/shape 一致，旧格式、越界、截断等继续拒绝；MFQ 显式开启也不改变 TQ 容器边界 | 受影响的旧格式选择、加载适配及默认 MFQ 依赖；不以兼容路径代替默认 TQ 验收 |
| 显式 MFQ 的 NINT/NVQ 计算 | 同一编码权重的独立解码与矩阵计算 | `csrc/tests/make_cpu_quant_fixtures.py` 的固定 payload、Python/CPU 解码和 FP64 点积；逐格式核对独立性 | 保留脚本中 NINT4/5/6/8、NVQ1-S/L、NVQ2J/3J 已列 profile 与两组几何；`mfq_cpu_quant_linear_test.cpp` 原界限 1e-5+1e-3×abs(ref)，`float_projection_test.cpp` 中 NINT 独立合成案例为 1e-5+1e-4×abs(ref) | 对应旧 MFQ 投影、CPU 调度、切片及类型分支；同仓原生调用生成的结果不算独立期望值 |
| MFQ 相关 Python 绑定与反向入口 | 独立计算或原执行一致性，逐案例注明 | 各格式 CPU/Python 解码加 Torch 矩阵/梯度公式；复用 `tests/test_format_completion_cuda.py`、`tests/test_nepq_kernels_cuda.py`、`tests/test_nepq_a_kernels_cuda.py` | 最低覆盖现有 NINT/zero、NVQ、MX、MXFP4-SQ、MXFP8-SQ、FP8-128SQ、NEPQ/稀疏残差九个输入反向导出及其 Python 调用；MX 反向已有 rtol=0.006、atol=0.03，NEPQ 及其余入口逐原案例保留。无现成独立案例的入口单列补齐并固化阈值，未完成不能删 | 必要计算迁到独立源后，只删旧宏包装/适配分支；保留 Python JIT/autograd 和反向内核 |
| Qwen35/Gemma4 原始权重基线 | 模型质量及既有执行一致性 | 原始 HF 权重、既有 WT2/MLX 参考流程与固定 token | `tests/test_native_wt2_reference.py`、`tests/test_wt2_reference.py` 对应原案例和标准，以及新原生逐层输出协议；不作为 TQ/MFQ packed 计算正确性的替代 | 已迁移的旧 reference 执行组织、typed 调用和旧引擎目标；保留 WT2 质量入口与输出 |

上表 CUDA C++ 测试位于 `csrc/engine/backends/cuda/tests/`；TQ 本身的内核没有该宏，不因迁移上层调用而删除。
任何其他待删除分支，必须先补齐“能力、类别、来源、具体案例/判据、删除项”的对应关系，不能用“按实际范围”留空后直接删除。
原有相对 RMS、精确比较等判据继续保留；统一严格比较所需的逐元素界限若原案例未定义，在阶段二单列固化，不能从 RMS 阈值直接换算。
对应关系、输入资产或判据尚未明确的项目不算源码完成；表中案例通过也不能代替阶段三的调用迁移和阶段四的完整验收。

**源码完成条件：** 需要保留的现有计算按原语义迁移；需要独立对照的部分具备独立计算源码、固定案例、资产来源和比较规则。
最低清单逐项落实，并区分默认 TQ 与显式 MFQ 的结果；原始 HF 基线不能替代同一份 packed weights 的独立计算。
结果身份、完整性、shape 和数据类型先检查，再按各案例原标准比较。缺失覆盖继续记为未完成，不以调用原生代码的包装代替独立参考。
本阶段只判断实现是否齐备，实际生成与数值通过情况在阶段四验收。

## 3. 迁移原生工具、Python 调用和构建关系

- 将 `csrc/commands/eval.cpp`、`diagnostics.cpp` 对旧 `with_model` 的调用，以及相关 typed generation 消费者迁到
  公共模型工厂、模型/State 和执行资源接口。保留逐层/批量 KL、生成检查、状态恢复、Graph、MTP 和中间结果导出。
  当前 `with_model` 定义与原生工具的宏条件不一致，需要实际迁移，不能认定这些工具已经适配。
- 点名迁移 `csrc/commands/minicpmo45.cpp`：composite、duplex、eval_batch 三处 `MiniCPMO45Runtime::load` 调用
  改用公共模型工厂、模型/State 及相应计算和 Duplex 接口，不再依赖旧 Runtime 或从命令读取其私有缓存状态。
  保留既有输入输出协议、文本/图像/音频准备、duplex 启动/步进/结束、批量评估及失败释放行为，不扩充原支持范围。
  该文件被原生 runtime 和 diagnostics 编入，不能因同时被 Torch runtime 使用就整体保留旧调用。
- 拆分 `csrc/commands/reference.cpp` 的职责：commands 只负责参数解析、任务选择和调用工具入口；Qwen35/Gemma4 模型模块
  提供逐层权重映射与装配、forward 和状态重置能力，定义正确的层序及层内 Attention、MLP、残差等计算语义。
  实际权重读取与缓存仍由 Loader/weights 负责。新公共整模型接口不等价于逐层接口，必须补齐受控逐层能力或等价低显存方案。
- WT2、KL 等质量评估及既有参考数据流程归 eval；原生计算检查和观测结果导出归 diagnostics。
  工具按模型接口组织“加载一层 → 遍历 chunks → 写回中间结果 → 释放该层”，保留必要的逐层检查流程；
  WT2 协议、磁盘中间文件和结果输出留在工具侧，不搬进 models。导出结果交给离线验证流程，由 `tests/numerics/`
  统一做严格数值比较和报告；原生工具不反向依赖验证模块，也不另写一套判据。
  外层调用者持有 Executor，负责进入执行 scope、调用 drain 并在完成后释放相关资源；模型不接收或持有 Executor。
- 保留逐层路径的每层每 chunk 状态重置、位置顺序、F32 磁盘中间结果回读后转 F16、选中后半段 F32 logits 输出。
  仅内存不足允许从常驻权重回退到逐层加载；其他异常继续报错，异步工作完成后才能释放权重和状态。
  现有 WT2 读取协议和逐块导出的阶段名称、切片含义保持一致，观测不改变原计算和状态推进。
- 将 Python Torch JIT 的张量适配、绑定及必要反向实现分到明确的源文件和构建入口，保留共享 CUDA 内核及其真实调用者。
  `tyloinfer/kernels/cuda/_ext.py`、`mfq_cuda.cpp` 和 `mx_matmul.py` 不是待退役的参考引擎；
  位置转换、attention gate 和 trace/context 分支按实际语义处理，不机械删除。
- 整理 `csrc/engine/CMakeLists.txt`、`csrc/engine/cuda.cmake` 及 models、CUDA backend、apps、eval、diagnostics
  的源文件和目标依赖。解决 `mfq-engine` 的 PUBLIC 宏经公共配置函数传给 Torch 库和程序的问题，保证相关头文件的类型、
  类成员和接口在各自目标中一致；不能只把一处 PUBLIC 改为 PRIVATE，或用另一个全局宏掩盖依赖。

**源码完成条件：** 本轮 CUDA 原生消费者必须全部使用新接口，包括 eval、diagnostics、reference 和 MiniCPM-o 命令；
不得以“明确保留”继续依赖旧 Runtime、`with_model`、`EngineInstance`、Text 或旧 typed generation 入口。
暂留的待退役旧引擎实现仅服务仍存在的 Torch 消费者，须明确调用者和退役条件，不再被 CUDA 原生目标调用；
这不要求删除仍有用途的 Python JIT/反向接口。源文件、include 和链接关系一致，逐层低显存行为和结果协议完整衔接，
模型计算、工具流程和验证判据各归其位，独立参考不再通过旧引擎运行。HIP/Metal 的适配不阻塞本条件；
不得因旧目标默认关闭就认定本轮相关调用已处理。

## 4. 验收替代能力

恢复相关测试改动、编译和运行后，验证从固定输入、参考生成、原生执行到结果比较的完整流程。
独立数值验证、原生执行一致性和模型质量评估分别验收，保留原有判据，不互相替代。
所有 CUDA 原生验收证据必须来自阶段三迁移后的替代路径，记录真实入口、构建目标、配置与案例身份。
保留的旧 Torch 路径只能提供其声明范围内的参考或迁移前对照，不能以旧路径通过代替新接口验收。

| 验收范围 | 必须覆盖的行为 |
| --- | --- |
| 案例与参考 | 固定实际输入及权重身份，参考生成来源独立、版本和精度可追溯；固定结果比较无需安装 Torch |
| 数值判定 | `tests/numerics/` 统一完成案例读取、结果对齐、误差判定和报告；沿用原标准检查输出与约定状态，缺失输出、身份不符、shape/dtype 不符和非预期 NaN 失败；区分通过、失败和未执行 |
| TQ/MFQ 最低覆盖 | 阶段二最低清单逐项有证据；默认 TQ、显式 MFQ 分开记录，同一 packed weights 计算正确性与原始 HF 权重质量评估分别判定，不互相替代 |
| 参考与质量工具 | Qwen35/Gemma4 的常驻/逐层加载、内存不足回退、磁盘中间结果、分块输出；WT2、KL 和有损质量基线保持原行为与限制 |
| MiniCPM-o 原生命令 | composite、duplex、eval_batch 均运行新接口路径，以固定输入检查既有输出、状态推进与失败释放；不能只看源码断言、旧 Runtime 结果或程序名称 |
| 执行与中间结果 | 保留的 prefill/decode、分块、Graph、batch、restore 和 MTP 检查，逐块 hidden/logits 导出的阶段、位置和精度 |
| 构建与分发 | CUDA 原生程序不查找或链接 LibTorch；本轮 CUDA Python JIT/反向功能、TQ 独立构建及 wheel 资产可用；HIP/Metal 不纳入本阶段验收 |

**完成条件：** 最低清单及本轮新增影响项都有对应类别的真实验收证据；原生证据全部来自替代路径，独立参考可重新生成，
固定结果可回归，MiniCPM-o 和其他 CUDA 工具、构建与分发通过验收。
仅有源码搜索、小样板、默认关闭目标或跳过执行均不算通过。仍禁止运行、缺设备或缺模型时，本阶段保持未完成，不进入最终删除。

## 5. 删除旧接口、旧路径和宏

仅在阶段四的 CUDA 验收完成后，按真实调用关系逐批删除已被替代的旧实现，不等待 HIP/Metal 适配或验收。

- 删除 `mfq-cuda-torch-engine`、`mfq-runtime-torch`、旧参考构建选项及专属依赖。旧 `with_model`、`EngineInstance`、
  Text 和 typed generation 入口在本轮 CUDA 及必要公共调用迁移后删除，不连带移除仍有用途的 CUDA 工具或 Python 功能。
  HIP/Metal 的旧调用登记为独立适配事项，不为其保留过渡接口或阻塞 CUDA 删除。
- 收敛生产头文件和实现，删除用于切换原生/Torch 计算及类型的旧分支；清理 `TYLOINFER_NATIVE_CUDA` 的定义、编译参数、
  生成脚本和本轮实际引用。同步 CUDA 必需的测试、JIT、打包及公共引用，保留共享内核及必要反向实现；
  对 HIP/Metal 仅记录公共接口变更及受影响调用，其实际适配和运行验收独立延期。
- 逐个明确路径删除无调用者的文件，不保留兼容别名、整套旧源码副本或替代性全局开关。
  `TYLOINFER_NATIVE_CUDA_CHECK`、`TYLOINFER_NATIVE_CUDA_RUNTIME`、平台宏和真实能力开关不是本宏，不按名称前缀一起删除。

**源码完成条件：** CUDA 及其必要公共代码和构建不再依赖该宏选择原生/Torch 实现，公共类型不再随它变化，本轮引用无悬空或隐藏旧副本。
文档中的历史说明可以保留，不用全仓字符串零命中代替完成判断。

## 整体完成条件

- 参考计算迁移保留原行为；所需独立参考、固定输入、结果和比较规则完整，原生工具已使用新接口。
- TQ/MFQ 最低验证清单落实，默认与兼容配置各有结果；CUDA 原生调用无旧接口回退，包含 MiniCPM-o 的验收证据均来自替代路径。
- 本轮 CUDA 旧 Torch 引擎路径和宏依赖已移除，CUDA 原生产品不依赖 LibTorch；相关 Python 算子、反向计算及必要公共消费者的能力没有丢失。
- 删除后完成受影响 CUDA 构建、数值、工具和分发的复验。HIP/Metal 的影响已登记，其适配和验收不约束本轮完成。
  CUDA 源码清理完成但未复验时，只能记为“源码完成，待验收”。

## 延期事项

| 事项 | 恢复后需要完成的工作 |
| --- | --- |
| 测试文件新增与迁移 | 按阶段二建立 `tests/numerics/` 并整理既有案例；同步阶段三、五影响的调用和旧路径断言，不降低原标准 |
| 案例资产与基准生成 | 固化实际输入、合成或外部 HF 权重的内容标识、框架/上游版本和配置，生成可追溯参考结果；不在禁止执行期间生成 |
| 编译与运行验收 | 执行阶段四及删除后的复验，确认真实编译定义、依赖、数值结果和功能，不用静态检查代替 |
| CUDA JIT 与打包验收 | CUDA 必要源码和公共引用随阶段三、五同步；恢复后核对实际 include/资源闭包及 wheel 安装 |
| HIP/Metal 适配与验收 | 单独记录公共接口变更、受影响调用和资源路径；后续独立完成源码适配、编译、运行与兼容性验收，不阻塞阶段三至五或本轮 CUDA 完成；不能假设 HIP 源自动重新生成 |

延期事项仍属于未完成工作。恢复前不改测试、不生成数据、不编译或运行程序，不因其他源码任务完成而一并关闭。
HIP/Metal 延期项不纳入 CUDA 删除门槛；与本次删除无关的模型能力扩展、其他后端全量重构也不作为前置项。

## 计划维护

- 已完成的任务从执行清单删除；未完成的源码、构建和运行验收继续保留，不追加逐提交记录或重复完整目录表。
- 以原分支的数值验证设计为基准，分别记录实现缺口、参考独立性和运行验证状态。
