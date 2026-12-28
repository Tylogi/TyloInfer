# 张量契约与纯编码层架构（`csrc/engine/tensor/`）

本文档定义引擎最底层基础模块 `csrc/engine/tensor/` 的分层、极薄 ABI 值头、所有权与生命周期契约，以及纯编码表示层（`encoding/`）的职责边界。

---

## 1. 职责边界

| 拥有 | 不拥有 |
| --- | --- |
| 最底层张量 ABI 值类型：`ScalarType`、`DeviceType`、`Device`、`TensorOptions`、`TensorView` | 设备内存分配器、CUDA Stream/Event、CUDA Graph 或 `Executor`（归 `backends/<device>/`） |
| 统一张量所有权句柄与表示基类：`TensorStorage`、`TensorImpl`、`DenseTensor`、`Tensor` | 数学前向算子与矩阵乘法 kernel（归 `ops/` 与 `backends/`） |
| 编码张量的纯表示元数据、逻辑几何描述与无状态编解码算法（`encoding/`，含 `ggml` / `gyro` / `tq` / `qsa`） | 可变权重缓存、专家驻留淘汰策略、KV/QSA RAM-SSD 策略与磁盘 IO 调度（归 `weights/` 与 `state/`） |
| 物理存储去重计量与视图/切片/reshape/步幅元数据变换 | 模型配置解析、JSON 读写与文件格式装配（归 `models/source/` 与 `weights/source/`） |

---

## 2. 目录与文件布局

```text
csrc/engine/tensor/
  types.h              # 极薄 ABI 值头（≤150 行）：ScalarType、scalar_size、DeviceType、Device、TensorOptions、TensorView 声明
  tensor.h             # 所有权句柄头（≤300 行）：TensorStorage、TensorImpl、DenseTensor、Tensor 声明（非平凡实现全部外置）
  tensor.cpp           # Tensor 句柄方法、设备/类型辅助与诊断格式化实现
  dense.cpp            # DenseTensor 构造、拷贝/克隆、物理字节去重统计实现
  views.cpp            # TensorView 溢出校验、步幅计算、contiguous/slice/reshape/transpose 视图变换实现
  encoding/
    encoded.h          # EncodedTensor 抽象基类（逻辑 [rows, cols]、多 buffer 寿命与搬迁基础框架）
    ggml/              # 改编自 ggml 的量化块定义、CPU 量化/反量化原语、GGUF 元数据基础与 GgmlQuantizedTensor 表示
    gyro/              # 改编自 agention-gyro 的规范码本与纯解码定义
    tq/                # TQ 逐行 1–8 bit 编码表示、逻辑几何与纯 CPU 编解码
    qsa/               # QSA 纯图像/TQ 编解码与行能量分配（不含可变缓存或 RAM/SSD 策略）
    fp8.h / mx.h / ... # 其余编码格式的纯表示元数据（仅描述 buffer 与逻辑几何，不含设备 kernel）
```

---

## 3. 依赖白名单与黑名单

`engine/tensor/` 位于引擎依赖图最底层：

| 文件集合 | 允许 `#include` | 明确禁止（黑名单） |
| --- | --- | --- |
| **`types.h`** | 仅 `<array>`、`<cstddef>`、`<cstdint>`（极简标准库） | `<memory>`、`<vector>`、`<string>`、`<ostream>`、`<functional>`、`tensor.h`、`encoding/*`、任何其他引擎目录 |
| **`tensor.h`** | `types.h`、必要标准库（`<memory>`、`<span>`、`<vector>` 等） | `encoding/*`、`ops/`、`weights/`、`models/`、`state/`、`generation/`、`scheduler/`、`requests/`、`backends/`、`nlohmann/json*.hpp`、`<fstream>` |
| **`tensor.cpp` / `dense.cpp` / `views.cpp`** | `tensor.h`、`engine/error.h` | `ops/`、`weights/`、`models/`、`state/`、`generation/`、`scheduler/`、`requests/`、`backends/` 私有 SDK |
| **`encoding/*.h`** | `types.h`、`tensor.h`、`encoding/encoded.h`、本格式纯基础头 | `backends/<device>/*`、`<cuda_runtime*.h>`、`weights/cache/*`、`state/*`、`models/*`、`nlohmann/json*.hpp`、`<fstream>` |
| **`encoding/**/*.cpp`** | 对应 `encoding/*.h`、C++ 标准库 | `backends/<device>/executor/*`、`weights/cache/*`、`state/*`、`models/*`、`transport/` |

> **调用方选择规则**：任何仅需要 `ScalarType`、`Device`、`TensorOptions` 或 `TensorView` 的头文件**必须**只 `#include "engine/tensor/types.h"`，禁止为此包含完整的 `tensor.h`。

---

## 4. 统一 Tensor 契约

### 4.1 值语义与句柄规则
- `Tensor` 是可拷贝、可移动的值对象，内部持有共享的 `std::shared_ptr<TensorImpl>`；模型、状态与公开算子一律传递 `Tensor` 值与引用，不暴露裸 `shared_ptr<TensorImpl>` 胶水。
- **句柄操作语义**：
  - 拷贝（copy）：共享底层 `TensorStorage`；
  - 赋值（assign）：替换所指句柄；
  - 视图（view / slice / reshape / transpose）：共享底层 backing，仅改变逻辑形状/步幅/偏移元数据；
  - 克隆（clone）：深拷贝数据到新 backing。
- **空句柄 vs 零元素张量**：未定义句柄（`!defined()`）与合法的零元素张量（`defined() && numel() == 0`）语义不同；接收可选张量的算子必须明确定义空句柄含义。
- **读写约定**：只读输入传 `const Tensor&`，显式就地输出传 `Tensor&`，新产出按值返回。引用不延长异步寿命；异步消费者必须持有 `Tensor` 句柄或显式租约（lease）并通过 `record_stream` 登记寿命。已发布的权重别名按约定只读。

### 4.2 逻辑几何 vs 物理计量
- 普通权重逻辑形状为 `[out, in]`，MoE 专家权重为 `[experts, out, in]`；分组权重保持声明顺序。
- `sizes` / `numel()` / `scalar_type()` / `nbytes()` 始终描述**逻辑数据**；物理内存占用由 `backing_nbytes()` 统计，覆盖全部辅助 buffer（scale、codebook、correction、index 等）并按真实 `TensorStorage` 去重。
- 裸指针与步幅访问（`TensorView`）只对稠密或受约束视图成立，不承诺适用于所有编码表示；不支持的 `cast` / `reshape` / `slice` 显式报错，绝不静默反量化或回退 CPU。

### 4.3 放置、驻留与身份
- **执行放置（placement）与当前驻留（residency）分离**：CPU 驻留权重不代表必须 CPU 计算；设备拷贝保留编码与辅助 buffer。
- **零隐式执行状态**：`Tensor` 与 `TensorImpl` 不包含数值 forward 虚函数，不自行创建 `Executor`、Stream 或执行作用域。
- **缓存与 Graph 身份**：所有缓存与 CUDA Graph key 必须基于真实底层 `TensorStorage` 与分配代际（allocation generation），严禁使用 `Tensor` 对象地址或逻辑形状相等作为身份依据。

---

## 5. 纯编码层（`encoding/`）契约

`encoding/` 只承载**静态格式表示与无状态纯编解码**：
1. **`EncodedTensor`**：统一管理逻辑二维形状 `[rows, columns]`、逻辑数据类型、多 buffer 枚举（`buffers()`）、异步流寿命登记（`record_stream()`）与跨设备搬迁（`relocated()` / `with_buffers()`）。
2. **`encoding/ggml/`**：持有 GGML 量化块布局、CPU 量化/反量化原语、GGUF 文件元数据基础与 `GgmlQuantizedTensor`（含可选输入旋转与行修正 buffer）；只保留实际使用的编码与元数据能力，不包含 `ggml-alloc` / `ggml-backend` 执行调度框架。
3. **`encoding/gyro/`**：持有 Gyro Trellis 规范码本与纯解码原语。
4. **`encoding/tq/`**：持有 TQ 逐行变精度格式（`RTRELL05`）表示与纯编解码。
5. **`encoding/qsa/`**：持有 QSA 纯图像结构、TQ CPU 编解码与行能量分配算法；所有可变精度策略、历史跟踪与 RAM/SSD 换入换出策略归属 `engine/state/kv/qsa/`，绝不反向侵入 `encoding/qsa/`。

---

## 6. 机器可校验门禁

| 门禁项 | 校验标准 |
| --- | --- |
| **TN1. 极薄 ABI 头约束** | `types.h` ≤ 150 行，仅包含基础标准库头（无 `<memory>`/`<vector>`/`<string>`/`<ostream>`）；`tensor.h` ≤ 300 行且不含非平凡视图算法或格式化函数体 |
| **TN2. 零上层反向依赖** | `engine/tensor/` 对 `ops/`、`weights/`、`models/`、`state/`、`generation/`、`scheduler/`、`requests/`、`backends/`、`transport/`、`host/` 的 `#include` 数 = `0` |
| **TN3. 零重依赖与 IO** | `engine/tensor/**/*.h` 中 `nlohmann/json*.hpp`、`<fstream>`、设备 SDK 头出现次数 = `0` |
| **TN4. 契约单测** | 覆盖视图溢出/步幅边界、空句柄 vs 零元素、物理 backing 去重计量、`EncodedTensor` 多 buffer 寿命登记与各格式纯 CPU 编解码正确性 |
