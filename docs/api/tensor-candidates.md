# Tensor 掩码、邻域运算与紧凑收集

这些是可独立组合的通用库原语，用于图像、体数据或特征候选点处理；不包含 SIFT 检测器、
尺度空间构建、关键点定位或描述子算法。公开入口为 `<plamatrix/tensor.h>` 和
`<plamatrix/nn/functional.h>`。完整可运行示例见 [tensor-candidates.cpp](../examples/tensor-candidates.cpp)。

## Bool、比较与逻辑运算

`kBool` 是一字节逻辑 dtype，不受 `PLAMATRIX_USE_FLOAT/DOUBLE` 开关控制。
支持工厂、CPU `from_blob`、`data_ptr<bool>()`、`item<bool>()`、视图、clone、copy 和设备/类型转换。
数值转 Bool 采用 `value != 0`，包括小数和 NaN；Bool 转数值为 0/1。`randn`、卷积、topk 和池化不接受 Bool。

```cpp
auto valid = input.gt(0.1).logical_and(input.lt(10.0));
auto values = input.masked_select(valid);
```

`eq/ne/gt/ge/lt/le` 提供自由函数和 Tensor 方法，接收同设备 Tensor 或数值标量，返回 Bool。
Tensor 操作数按尾轴广播；数值类型按 Bool → Int64 → Float32 → Float64 提升。
整数标量与 Int64 的比较保持完整 64 位精度；浮点标量保持浮点输入的 dtype，
对整数输入使用当前默认浮点类型。超出 Index 范围的无符号标量抛出 `out_of_range`。
`logical_and/or/not` 同样有自由函数和方法，非 Bool 输入先按非零转真。
设备或广播形状不匹配抛出 `invalid_argument`。

CUDA 连续输入的标量比较按值传递参数，省去标量 Tensor 分配与上传。先包裹标量再提升类型，
保留 UInt8/UInt16/Int32 的整数环绕、Int64 的完整精度和浮点 NaN 比较规则；需要提升的输入仍在设备转换。
例如 UInt8 的 `eq(Index(-1))` 与包裹后的 255 比较。非连续输入沿用通用路径。
数值逻辑输入的非零检测也复用此实现，结果始终为独立 Bool Tensor，普通操作仍同步返回。
首次比较前设置 `PLAMATRIX_TENSOR_DISABLE_SCALAR_PREDICATES=1` 可对照原标量 Tensor 路径。

## 池化

```cpp
namespace F = plamatrix::nn::functional;
auto pooled = F::max_pool3d(input,
    F::MaxPool3dFuncOptions(3).stride(1).padding(1));
auto tied_maxima = input.eq(pooled);
```

`max_pool2d` 接收 CHW/NCHW；`max_pool3d` 接收 CDHW/NCDHW。输入为启用的浮点 dtype，
返回与输入同 dtype、同设备的独立连续 Tensor。通道、空间维必须为正，允许空 batch。
`MaxPool2d/3dFuncOptions` 与对应 `nn::MaxPool2d/3dOptions` 使用同一参数类型：

| 参数 | 默认及语义 |
| --- | --- |
| kernel_size | 构造时指定；标量或各轴数组，必须为正 |
| stride | 构造时的 kernel_size；标量或各轴数组，必须为正 |
| padding | 0；各轴在 0 到 kernel_size/2 之间 |
| dilation | 1；采样间隔，必须为正 |
| ceil_mode | false；true 时向上取整，仍排除起点完全落在右侧 padding 的窗口 |

补边按负无穷处理，窗口中的 NaN 传播到输出。参数和输出尺寸规则参考
[LibTorch pooling options](https://github.com/pytorch/pytorch/blob/main/torch/csrc/api/include/torch/nn/options/pooling.h)。
当前仅提供 functional 前向值输出，不提供 with_indices、池化模块或 autograd。

CUDA 二维 3×3、stride/dilation=1 使用共享内存分块，支持 CHW/NCHW、各轴 padding 0/1 和 ceil_mode。
非连续输入按原规则先在设备物化，偏移视图直接访问；超出内部快路径索引范围及其他池化配置
继续使用通用实现。返回值、NaN/相等值处理及同步边界保持。
首次调用前设置 `PLAMATRIX_TENSOR_DISABLE_TILED_POOL=1` 可用于正确性和性能对照。

## 严格或非严格局部极值

```cpp
auto mask = plamatrix::local_extrema3d(volume,
    plamatrix::LocalExtremaOptions(3).threshold(0.1));
auto coordinates = mask.nonzero();
auto strengths = volume.masked_select(mask);
```

`local_extrema2d/3d` 是 **PlaMatrix 扩展**，LibTorch 没有同名接口。
参数采用相同的 options 风格，返回同形状、同设备的 Bool 掩码。
只比较最后 2/3 个轴，前面的 batch/channel 彼此独立；接受 D 到 D+2 维浮点 Tensor。
三维 3×3×3 窗口对中心之外的 26 个位置比较，能够表达尺度轴与空间轴共同构成的邻域需求。

| LocalExtremaOptions 参数 | 默认及语义 |
| --- | --- |
| kernel_size | 3；统一的奇数边长，至少 3 |
| strict | true；必须严格大于所有邻居，或严格小于所有邻居；false 时允许相等 |
| maxima / minima | 均 true；分别启用局部最大/最小，不能同时关闭 |
| threshold | 0；保留 `abs(center) >= threshold`，必须有限且非负 |
| exclude_border | true；窗口超出任一空间边界时拒绝该中心；false 时只比较范围内邻居 |

中心或任一参与比较的邻居为 NaN/Inf 时，该中心不入选。
默认严格比较会拒绝平台；池化后 `input.eq(pooled)` 会保留平台，两者语义不同。
极值内核直接读取邻居，不构建展开窗口，也不需要先创建最大池化和最小池化的临时结果。

## 精确大小与固定容量收集

| API | 输出及顺序 | 容量/同步 |
| --- | --- | --- |
| `nonzero(input)` / `input.nonzero()` | Int64 `[K, rank]`，按 C order 的非零坐标 | 读取设备计数以分配精确大小 |
| `nonzero_static(input, size, fill_value=-1)` | Int64 `[size, rank]`，相同顺序 | 超出容量截断，不足时整行填 fill_value；不读取主机计数 |
| `masked_select(input, mask)` / 方法 | 输入 dtype 的一维 Tensor，按广播后 C order 收集 | mask 必须 Bool；读取计数以分配精确大小 |

所有结果留在输入设备。零值不入选，NaN 为非零；空输入、无候选、标量均支持。
标量 `nonzero` 返回 `[1,0]` 或 `[0,0]`。固定容量接口的 size 必须非负；
`fill_value` 可用完整 Int64，调用方应选取与有效坐标不混淆的填充值。
命名、坐标顺序、广播和固定容量规则参照
[torch.nonzero](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html)、
[torch.nonzero_static](https://docs.pytorch.org/docs/stable/generated/torch.nonzero_static.html) 和
[torch.masked_select](https://docs.pytorch.org/docs/stable/generated/torch.masked_select.html)。
当前未提供 nonzero 的 tuple/as_tuple 和 out 重载。

## 设备与执行边界

默认仍按 CUDA → OpenCL → Vulkan → CPU 自动选择；显式设备严格检查。CPU、CUDA、OpenCL
和 Vulkan 均有原生实现。Vulkan 浮点目前仅 Float32；Int64 和 Bool 不要求 shaderInt64/8bit 存储。
Bool 的 Vulkan 存储在内部按四字节补齐，公开元素大小、形状及字节顺序不变。

CPU 紧凑收集复用内部 exclusiveScan，CUDA 使用 CUB Flagged 直接收集递增 Int64 索引和数量，
不分配临时 Bool values，也不执行值收集内核。CUDA 临时存储由 Tensor Context 持有，
在 context 互斥锁内租用并绑定原 execution stream；最多缓存 16 MiB，更大请求在调用后释放。
租约保留 ExecutionContext，按所属设备和 stream 释放；跨 stream 复用被拒绝，执行失败后丢弃缓存。
自动生成的索引不需要通用 gather/scatter 的状态批次；CUB/runtime 错误和流执行错误仍检查。
portable 后端使用
工作组扫描、组间前缀和及稳定散射。OpenCL/Vulkan 目前组间前缀和由单个设备工作项扫描，
超大输入尚未采用多级扫描；不能据此宣称大规模吞吐达到 CUDA/CUB 水平。
portable 参数经范围检查，超出其 32 位索引/字偏移范围抛出异常。

相同 dtype 的 GPU 广播和非连续物化现在复用 [通用 stride 内核](tensor-primitives.md)，保持设备驻留；
同设备混合 dtype 转换在原设备完成，缺少 shaderInt64 的 Vulkan 视图物化使用双 uint32 兼容内核。
显式跨设备转换仍可能通过主机中转。
`nonzero_static` 避免主机计数读取，
但所有公开操作仍在返回前同步；目前不承诺异步执行或 CUDA Graph。
CUDA 压缩临时存储的跨调用复用是内部优化，不提供调用方工作区接口。

CUDA 的精确大小 `nonzero/masked_select` 在元素数不超过 INT32_MAX 且支持主机映射/UVA 时，
由 CUB 写入 Context 已有映射槽，完成同步后读取数量；无需单独分配/复制设备计数 Tensor。
映射状态缓冲首次需要时懒分配，每 Context 至多 16 KiB，与索引/类型转换共用，没有独立计数缓冲。
该内部计数扩展为 Index，公开坐标仍为 Int64。输入更大、映射不可用或禁用时保留原 Int64 计数回读。
只读取有效索引前缀；固定容量收集的填充与截断保持。rank≤8 的 CUDA 坐标形状按值传入，
避免形状 Tensor 上传；高 rank 保留通用实现。完整 Index 坐标、填充值、offset 和顺序均保持。
首次调用前设置 `PLAMATRIX_TENSOR_DISABLE_MAPPED_COUNT=1` 或
`PLAMATRIX_TENSOR_DISABLE_INLINE_COORDINATES=1` 可分别对照旧路径。
映射计数不经过 Storage 下载计数器，但仍有设备到主机的小计数写入及完成同步，不能解释为无通信。

构建时无新增开关；Vulkan 需部署新 shader `ops_candidates.spv`。
单测见 `test/unit/tensor/candidates_test.cpp`，覆盖各后端、扫描块边界、类型转换、空输入、
广播、严格邻居比较、边界、阈值、非有限数以及带 dilation/ceil_mode 的池化。

```bash
cmake --build build --target plamatrix_tensor_tests tensor_candidates_example
ctest --test-dir build --output-on-failure -R Candidates
```

## 按块返回三维极值坐标

`block_extrema3d(volume, spatial_border = 1)` 接受 CPU 或 CUDA 的 Float32/Float64 三维张量，
形状为 [D,H,W]。边距 b 至少为 1。从 (1,b,b) 开始，沿各轴以步长 2 扫描 2×2×2 块。
每块选择首个最大值和首个最小值。最大值须非负，最小值须非正且位置与最大值不同。
同块并列取 C 顺序最先者。候选必须严格优于其 26 邻域中所有块外样本，遇到 NaN 比较失败。
最外侧的深度平面和空间边距内的样本不能输出，但尾块中的这些样本仍参与块内比较。

结果为同设备 Int64 [N,3]，列为深度、行、列。块按 C 顺序排列，每块先最大后最小。
没有候选时返回 [0,3]。这与逐点的邻域极值掩码语义不同。下游可以检查
`PLAMATRIX_TENSOR_BLOCK_EXTREMA_API` 判断当前头文件是否提供该函数。
