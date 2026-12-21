# Tensor 与二维卷积

公开入口是 `<plamatrix/tensor.h>`、`<plamatrix/nn/functional.h>`、`<plamatrix/nn.h>`。
类型属于内联版本命名空间 `plamatrix::v1`，可直接写 `plamatrix::Tensor`。
现有 `<plamatrix/plamatrix.h>` 继续作为 Eigen 风格矩阵入口；Tensor/nn 通过上述头文件显式引入。
独立的设备/标量描述位于 `core/device.h`、`core/scalar_type.h`；卷积参数集中在 `nn/options/conv.h`。
现有 Tensor/nn include 路径继续有效，也可按需使用 `nn/options.h`、`nn/modules.h`。
实现分层和扩展位置见 [Tensor 架构](../architecture.md#tensor)。

## 默认设备与类型

`Tensor` 是动态 rank、动态 dtype 的共享存储句柄。支持启用的 `kFloat32/kFloat64` 和独立的 `kInt64/kInt32/kUInt8/kUInt16/kBool`。
卷积仅接受浮点类型；Int64 的创建/转换与 topk 索引用法见 [Tensor topk](tensor-selection.md)。
Bool、池化、掩码与候选收集见 [邻域运算 API](tensor-candidates.md)。
pad/视图、广播数学与归约、索引、位运算和批量求解见 [通用运算 API](tensor-primitives.md)。
`TensorOptions` 保存可选的 dtype/device；创建 Tensor 时未指定 dtype 使用 `kFloat32`，
未指定 device 使用 `kAuto`，按以下顺序选择：

1. 已编译且可初始化的 CUDA GPU。
2. 已编译、具备在线编译器和相应精度能力的 OpenCL GPU。
3. 已编译且可初始化的 Vulkan Compute 设备（浮点仅 float32；另支持 Int64 存储与选择）。
4. CPU。

同一后端按枚举索引顺序尝试，跳过无法初始化或不支持 dtype 的设备。每种 dtype 的自动选择结果在进程中缓存。
仅在设备探测/初始化及能力检查阶段回退；分配失败、shader 编译失败或执行错误向调用方传播，避免隐藏业务错误。
禁用的后端不参与探测。运行时检测不会安装 SDK 或启用构建时关闭的后端。

```cpp
namespace pm = plamatrix;
auto x = pm::zeros({1, 32, 128, 128}); // 优先 GPU
auto actual = x.device();            // 已解析的具体设备，不是 kAuto
auto host = x.cpu();                 // 显式下载
auto fp64 = host.to(pm::kFloat64);   // 保持 CPU 设备并转换 dtype
auto cuda = host.to(pm::Device(pm::kCUDA, 0)); // 严格指定；不可用则报错
```

`defaultDevice(dtype)` 查询实际默认设备，`isAvailable(device, dtype)` 查询某设备能否初始化并支持 dtype。
仅开启 double 的构建需要显式设置 `.dtype(kFloat64)`。
卷积输入必须具有相同的具体设备（包括索引）及 dtype，输出留在该设备；不会自动迁移不匹配的操作数。
比较运算允许同设备的混合 dtype，按其类型提升规则处理。
现有 Matrix 的自动调度规则不受 Tensor 设备选择影响。

CUDA 11.2+ 且设备支持流序内存池时，Tensor 使用独立池复用空闲显存。释放阈值为 128 MiB，
CUDA 在同步点尝试归还超过阈值的空闲页；活跃 Tensor 可以超过该阈值。它不是显存占用硬上限。
池随缓存的 Tensor Context 存活，不会更改 CUDA 当前内存池或 Matrix 的分配器设置。
不支持时使用原分配路径；在首次非空 CUDA Tensor 分配前设置 `PLAMATRIX_TENSOR_DISABLE_CUDA_POOL=1`
可以禁用复用。机制参考 [NVIDIA 流序分配说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)。

常规 Tensor 操作和分配仍同步完成。通过 `data_ptr()` 交给原生异步流时，调用方须持有 Tensor/视图所有者，
直到该流完成访问，再释放最后一个所有者；释放的块会按 Tensor Context 的流序归还并复用。

支持上述 CUDA 池时，Context 按实际容量缓存空闲块，合计最多 64 MiB、256 块。
公开 `empty` 仍精确申请。部分同流写入的内部结果在 64 B～16 MiB 范围内向上分桶，额外容量不超过 12.5%，
不会把小块提升到普通块额度。分桶分配遇到显存不足时，先回收空闲缓存再按原始字节数重试。
普通块范围为 4 KiB～16 MiB；1～4095 byte 的小块另受最多 32 块的额度限制，并计入上述总上限。
小块额度、总块数或字节预算不足时直接归还 CUDA 池，不逐出普通缓存块；普通块遇到数量压力优先淘汰最久未归还的容量档，字节压力优先淘汰大块。
流已完成时直接标记可复用；否则记录完成事件，仅在事件完成后才能再次返回该地址。
缓存命中不再提交分配或增加等待，返回的内存仍已就绪；未命中时，只有将由同一流写满的内部结果可以把分配等待合并到后续的完成等待。
活跃 Tensor/视图不进入空闲列表，最后一个所有者释放后才能回收；跨 dtype 可复用相同物理字节数。
Bool/UInt8/UInt16 Storage 已有的 4 byte 补齐计入物理申请，分桶容量不会扩展逻辑视图，也不会初始化 empty 内容。
该缓存上限及内部 `cachedBytes()` 只统计缓存块的数据字节，不包含活跃内存、管理元数据，
也不表示驱动或 CUDA 池保留的显存；池保留页仍按原释放阈值处理。
首次非空 CUDA 分配前设置 `PLAMATRIX_TENSOR_DISABLE_READY_CACHE=1` 保留仅使用 CUDA 池的路径。
仅需禁用小块缓存时，在首次非空 CUDA 分配、Context 的池创建前设置
`PLAMATRIX_TENSOR_DISABLE_SMALL_CACHE=1`，普通块继续按原策略缓存。
内部 trim 同时清除此缓存并等待回收，保留活跃对象；内存不足时释放空闲块后重试一次。
小块策略只改变私有缓存实现，公开 Tensor API 与布局保持。

拥有型 CPU Tensor 默认按精确申请字节数复用空闲块，不影响 Matrix 分配器。每个 CPU Context 最多保留
64 MiB 空闲数据块，仅缓存 4 KiB～16 MiB 的单块；小块/大块直接释放。超限时淘汰大块，分配失败时
释放缓存再重试一次。该上限不包含活跃 Tensor 和少量缓存管理元数据，活跃内存可以超过 64 MiB。
不增加活跃缓冲的申请尺寸，卷积工作区预算继续按原字节数检查；`empty` 的内容仍未初始化。
在首次非空 CPU 分配前设置 `PLAMATRIX_TENSOR_DISABLE_CPU_POOL=1` 可验证原分配路径。
缓存随 Context 存活，当前没有公开清缓存 API；内部 trim 不影响活跃对象或视图。
通过原生 CPU 线程访问 `data_ptr()` 时，同样须保留所有者直到访问结束。

## 存储、视图与转换

- `TensorOptions` 的 `.dtype(...)`、`.device(...)` 返回修改后的副本，不修改原对象；
  更新已有配置需要赋值，如 `options = options.device(kCPU)`。
  `has_dtype/has_device`、`dtype_opt/device_opt` 区分未指定字段，传 `std::nullopt` 清除指定状态；
  `merge_in(other)` 仅覆盖 other 明确指定的字段。
- `empty/zeros/ones/full/randn(shape, options)` 创建 Tensor。`empty` 不初始化内容。
- 普通复制、赋值共享存储；`clone()` 深拷贝。与拥有型 Matrix 的深拷贝语义不同。
- 连续布局为 C order，最后一维步长为 1。`sizes/strides/size/stride/dim/numel` 查询元数据，维度索引允许负数。
- `permute/transpose` 创建共享视图；`view` 按 shape/stride 兼容性拆分或合并连续维度，
  支持兼容的非连续布局，允许一个 `-1` 推断维度。无法共享数据的变形抛出 `invalid_argument`。
- `reshape` 优先创建兼容视图，必要时复制；`contiguous` 已连续时返回别名，否则复制为 C order。
- `clone` 与产生新分配的 `to` 保留当前支持的稠密布局 stride；`contiguous` 明确请求连续布局。
- `to(options)` 仅更改明确指定的字段，其余继承源 Tensor。空 options 保持原设备和 dtype；
  显式 `.device(kAuto)` 才重新执行 GPU 优先选择。
  同时支持 `to(device)`、`to(dtype)`、`to(device, dtype)`、`to(other_tensor)`；后者采用 other 的设备和 dtype。
  `scalar_type()` 是 dtype 查询入口，`is_cpu/is_cuda` 查询实际设备类型。
- `to(..., non_blocking=false, copy=false)` 在设备和 dtype 均相同时返回别名，`copy=true` 强制独立存储。
- `fill_/zero_` 修改逻辑元素；`copy_(source, non_blocking=false)` 按尾轴对齐广播 source，
  source 对应轴须等长或为 1，source 的 rank 不得超过目标；允许标量源、跨 dtype 和跨设备复制。
  目标形状、dtype、device 不变；不兼容广播在写入前报错，对重叠视图先保存源值。
- `from_blob` 当前只借用 CPU 连续内存；即使只提供 dtype，未指定 device 仍按指针借用语义使用 CPU。
  显式 Auto/GPU 不接受；调用方负责缓冲区生命周期，不自动上传。
- `data_ptr<T>()` 检查 dtype，返回 CPU/CUDA 指针且不隐式下载。CUDA 指针只能由设备代码访问；
  非空 OpenCL/Vulkan 缓冲区没有该类地址，调用会报错。主机读取应先 `cpu()`。
  所有后端的空 Tensor 和空视图在 dtype 检查通过后返回 `nullptr`。
- `Tensor{}` 是未定义句柄；`empty({})` 是有一个元素的零维标量；含零长度轴的形状是已定义空 Tensor。

当前 `randn` 和部分显式跨设备传输使用主机生成/中转路径。fill_/zero_ 和 zeros/ones/full 在目标设备直接填充，
不创建整段主机数组；稠密、间隔视图和重叠窗口均保留原修改范围及标量转换规则。
GPU 小视图的 cpu()/item() 只下载逻辑元素：CUDA/OpenCL 连续视图直接读取区间，其他 GPU 布局先在设备整理。
向非重叠 GPU 视图 copy_ 主机数据时，只上传逻辑输入并在设备写入，不读取整个父存储。
同设备的跨 dtype 转换、copy_ 与非连续物化
均在原设备完成；Vulkan 缺少 shaderInt64 时使用双 uint32 内核。浮点转整数先校验，
只回读四字节状态，越界或非有限值抛出 out_of_range 且不写目标。
其他地址范围和 dtype 限制见 [Tensor 通用运算](tensor-primitives.md)。
同设备完整连续 Tensor 的 `clone` 使用设备间拷贝。连续 GPU 输入的卷积全流程在设备上完成。
常规 Tensor 操作在返回前同步；`synchronize()` 提供显式等待及错误报告入口。
可选 [TensorBatch](tensor-batch.md) 通过独立完成句柄提交受限 CUDA 算术、比较和条件选择图，其输出只在 wait 后开放。
`to/copy_` 接受 `non_blocking` 参数以便调用形式一致，目前该请求仍同步完成。
不同句柄共享存储时，调用方负责避免并发读写。

```cpp
const auto base = pm::TensorOptions().dtype(pm::kFloat64).device(pm::kCPU);
const auto gpu_options = base.device(pm::kAuto); // base 仍是 CPU
auto x = pm::ones({2, 3}, base);
auto same = x.to(pm::TensorOptions().device(pm::kCPU)); // 保持 Float64，别名
auto independent = x.to(pm::TensorOptions(), false, true); // 强制复制
independent.copy_(pm::full({3}, 2.5, base)); // 广播到 [2, 3]
auto transposed = x.transpose(0, 1);
auto view = transposed.view({3, 1, 2}); // 非连续但 stride 兼容，共享存储
auto cloned = transposed.clone();      // 独立存储，保留转置 stride
auto contiguous = transposed.contiguous(); // C order
```

本段已实现接口参照 LibTorch 的 [TensorOptions](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorOptions.h)、
[view](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html) 和
[copy_](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.copy_.html) 语义。
仍未提供 memory_format/channels_last、非阻塞执行、完整索引/算术和 autograd；
`from_blob` 没有自定义 stride/deleter/CUDA 指针重载，设备索引省略时仍取 0。
安全快照重叠 copy 是本库额外保证，不承诺与 LibTorch 每一种重叠错误行为相同。

## 函数式卷积

```cpp
namespace F = plamatrix::nn::functional;
auto y = F::conv2d(x, weight,
    F::Conv2dFuncOptions().bias(bias).stride(1).padding(1).dilation(1).groups(1));
```

输入固定为四维 NCHW，权重为 `[Cout, Cin/groups, Kh, Kw]`，bias 可省略，否则为 `[Cout]`。
数学语义为互相关，不翻转卷积核。`stride/padding/dilation` 可传一个标量或 `{h, w}`；
padding 是各方向两侧对称的零填充，`padding({h,w})` 不表示四边独立 padding。
groups 必须整除 Cin 和 Cout，包含 depthwise 及输出通道倍增情形。

```text
effective_Kh = dilation_h * (Kh - 1) + 1
Hout = floor((H + 2 * padding_h - effective_Kh) / stride_h) + 1
```

宽度同理。batch 可为零；通道、高宽和核尺寸必须为正，输出高宽也必须为正。
非法形状/参数、混合 dtype/device 抛出 `invalid_argument`；尺寸和字节溢出抛出 `overflow_error`。
GPU 路径先检查元素总数、坐标及 kernel 参数的 uint32 范围，CUDA GEMM 另检查 cuBLAS int 维度。

普通卷积使用分块 im2col、GEMM、输出整理及 bias，空间位置分块，逐 batch/group 执行。
CPU 使用现有 native GEMM，CUDA 使用全精度 cuBLAS，OpenCL/Vulkan 使用 8×8 分块 GEMM。
`1×1/stride=1/padding=0` 直接使用输入和输出缓冲区做 GEMM，不分配展开工作区。
CPU/CUDA 对 `groups=Cin=Cout`、stride/dilation 均为 1 的 3×3、5×5、7×7、
1×{3,5,7}、{3,5,7}×1 卷积直接计算，不分配 patches/product。
CUDA 以 32×8 输出块共享输入邻域，单次提交覆盖全部 batch/channel；CPU 按行内小块并行。
其他卷积继续使用上述 GEMM 路径。连续视图的非零存储偏移也会正确处理：直接路径使用偏移后的指针，
旧设备 GEMM 路径在设备内规范化输入，必要时通过临时输出写回指定视图。

`workspaceLimitBytes()` 默认 64 MiB，约束 patches 与乘积临时缓冲的合计申请字节，
不包含输入、输出、非连续输入物化、参数、后端程序/驱动分配池。
普通卷积至少需要 `(Cin/groups*Kh*Kw + Cout/groups)*sizeof(Scalar)` 字节，否则报错。
pointwise 可使用零预算；空 batch 不需要工作区。小型 depthwise 直接路径的 `workspaceBytes()` 为 0，
仍保留普通卷积的最小预算参数检查。不同后端归约顺序可不同，不保证逐位一致。

`conv2dOut(x, weight, output, options)` 可以复用形状、设备、dtype 匹配的连续输出分配。
输出不得与 input、weight、bias 共享存储或重叠的 CPU 物理缓冲区，包含独立 `from_blob` 产生的重叠内存。

## 可复用模块

```cpp
namespace pm = plamatrix;
pm::nn::Conv2d conv(pm::nn::Conv2dOptions(32, 64, 3).padding(1));
conv.weight.copy_(trained_weight);
conv.bias.copy_(trained_bias);
pm::Tensor output;
conv.apply(input, output);  // 复用工作区和合适的 output
auto another = conv.forward(input);
```

构造时按 options 选择设备，权重初始化为 `[-1/sqrt(fan_in), +1/sqrt(fan_in)]` 均匀分布，bias 同界。
`.bias(false)` 不创建 bias。公开 weight/bias 为 Tensor 句柄；允许原地更新值，形状必须与模块配置一致。
不持有额外的打包权重缓存，因此参数原地修改后下一次执行直接读取最新设备值。
`.to(device)`/`.to(dtype)` 转换模块参数并释放旧工作区。`workspaceBytes()` 查询保留的算法工作区字节。
模块可移动、不可复制；同一实例不支持并发 forward/apply。

本模块提供前向数值运算，不提供 autograd、优化器、完整 ModuleHolder/序列化框架或 LibTorch ABI 兼容。
可运行示例见 [tensor-convolution.cpp](../examples/tensor-convolution.cpp)。
