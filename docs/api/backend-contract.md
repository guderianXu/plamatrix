# 后端集成契约 v1

PlaPoint、PlaBundle 等库通过 `<plamatrix/backend/v1/...>` 头文件和
`plamatrix::backend::v1` 命名空间调用显式设备执行与通用数值原语。
源码构建和安装包均通过 `plamatrix::plamatrix` 提供头文件、链接库和后端编译配置。
通用矩阵和向量运算使用 `<plamatrix/plamatrix.h>`。

| 头文件（相对于 `plamatrix/backend/v1/`） | 用途 |
| --- | --- |
| `device.h` | 编译期设备选择 `Device` |
| `execution.h`、`execution_policy.h` | 运行时设备、能力、执行上下文，以及当前线程的自动选路策略 |
| `resident_matrix.h`、`matrix_view.h` | 驻留矩阵、非拥有视图和显式主机传输 |
| `indexing.h`、`grouping.h`、`reduction.h`、`statistics.h` | 行索引、扫描、分组、归约、有限值统计 |
| `small_matrix.h` | 3×3 SVD 和批量对称特征分解 |
| `sparse_solver.h` | 驻留 CSR 矩阵、向量和预条件共轭梯度 |
| `schur.h`、`levenberg_marquardt.h`、`robust_loss.h` | 通用块正规方程、Schur 补求解、阻尼策略和 Huber 损失 |
| `cuda.h` | CUDA 构建中的上下文 stream 借用与错误检查（`cuda` 子命名空间） |
| `opencl_runtime.h`、`opencl_execution.h` | OpenCL 设备探测、程序缓存与队列、缓冲区、kernel 封装（`opencl` 子命名空间） |
| `vulkan_capabilities.h` | Vulkan 设备可用性检查（`vulkan` 子命名空间） |

v1 的源码兼容范围由各头文件显式导入的名称界定。内部头文件和通过这些头文件传递包含的
其他名称属于 PlaMatrix 实现。跨库二进制须使用同一 PlaMatrix 构建，尤其应共享标量类型、
设备后端和编译器配置。需要破坏源码兼容性的变更通过新版本引入。

CPU 构建可使用设备探测来获知 OpenCL 或 Vulkan 是否可用。调用原生 CUDA 接口须启用
`PLAMATRIX_WITH_CUDA`，使用 `opencl_execution.h` 须启用 `PLAMATRIX_WITH_OPENCL`。
驻留对象和视图遵循所关联上下文的设备和生命周期约束。调用者必须使异步操作使用的
输入、输出、工作区和 stream 保持有效，直至操作完成。PlaMatrix 管理后端执行和通用数值
实现，点云算法与束平差模型分别由 PlaPoint 与 PlaBundle 管理。

CUDA 上下文创建、常驻缓冲区传输与 Tensor 操作在需要时临时切换设备，
在正常或异常退出时恢复先前的设备。借用原生流后，调用方仍需在匹配的设备上自行提交工作。
CUDA GEMM、稠密分解、Tensor 线性求解和常驻 PCG 在每次调用中独占借用库句柄并重新绑定流。
每个设备按主机标量、设备标量和严格数学模式分开缓存 cuBLAS 句柄，另有独立的 cuSOLVER 缓存。
每组最多保留两个空闲句柄。句柄归还发生在操作结束时，避免在线程退出回调里调用 CUDA。

通用优化原语的参数、布局和生命周期见 [非线性优化](optimization.md) 和
[后端实现](backend-internals.md)。
