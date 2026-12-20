# Tensor topk 与 top-2

引入 `<plamatrix/tensor.h>`，使用 `plamatrix::topk` 或 `Tensor::topk`。
两者返回 `std::tuple<Tensor, Tensor>`，依次为 values 和 indices。

```cpp
namespace pm = plamatrix;
auto input = pm::randn({32, 1024}); // 默认 GPU 优先
auto [values, indices] = pm::topk(input, 2); // 每行最大的两个值及位置
auto [nearest_distances, nearest_indices] = input.topk(2, -1, false, true);
auto host_indices = nearest_indices.cpu();
auto first_index = host_indices.data_ptr<pm::Index>()[0];
```

可运行的非负距离示例见 [tensor-topk.cpp](../examples/tensor-topk.cpp)。

## 参数与返回值

```cpp
std::tuple<Tensor, Tensor> topk(
    const Tensor& input, Index k, Index dim = -1,
    bool largest = true, bool sorted = true);
```

- 支持启用的 Float32/Float64，以及 Int64 输入。`kInt64` 与 `kLong` 均表示 64 位有符号整数。
- Bool 输入抛出 `invalid_argument`；掩码收集使用 [nonzero/masked_select](tensor-candidates.md)。
- UInt8/UInt16/Int32 输入经 Int64 选择后将 values 转回源 dtype，索引仍为 Int64；这些转换在原设备完成。
- `dim` 默认为最后一维，支持负数；`0 <= k <= size(dim)`，非法 k 抛出 `invalid_argument`，非法维度抛出 `out_of_range`。
- `largest=true` 选择最大值，false 选择最小值。选择的是不同位置，重复数值不会去重。
- `sorted=true` 按选择方向排序。false 不要求顺序；当前实现仍返回排序结果。
- values 与输入 dtype 相同；indices 为 Int64，索引相对于被选择的轴，均从 0 开始。
- 两个输出均为独立的 C order Tensor，留在输入的具体设备上；输入不会被修改。
  对普通输入，仅 dim 轴替换为 k；不删除该轴。
- NaN 比所有非 NaN 值大：选最大值时优先返回 NaN，选最小值时放在最后。
  相等值（包括多个 NaN、正负零）按较小源索引优先；这是本库的确定性保证。
  [PyTorch topk](https://docs.pytorch.org/docs/stable/generated/torch.topk.html) 不保证相等值的索引稳定，
  因而重复值时不承诺与某一 PyTorch 后端返回相同的索引。
- `k=0` 为普通输入返回空输出；其他非选择轴为 0 时同样返回空输出。
  零维标量与 PyTorch 一致，允许 dim=0/-1、k=0/1，返回该标量和标量索引 0。
- 不提供 `topk_out`、autograd 或异步提交；与当前 Tensor 操作一样，返回前同步。

## 算法与设备

`k=1/2` 有专用路径。CPU 每个 lane 一次扫描，仅保留两个候选；CUDA/OpenCL/Vulkan
每个 lane 使用 64 个线程/工作项，先局部扫描，再合并两个候选。按被选轴长度线性扫描，
无需完整排序，也不分配轴长度大小的展开或排序工作区。

一般 k：CPU 使用 `partial_sort`，复用一个轴长度的索引缓冲；GPU 对每个 lane 重复选取下一个候选，
时间复杂度为 O(axis_length × k)，适合较小 k，当前没有为较大 k 提供 radix/分块排序算法。
CUDA 使用 64 位元素偏移。portable 内核使用经过范围检查的 uint32 参数/字偏移，超出范围报错。

连续 GPU 输入的选择及输出写入全程在设备上进行。非连续输入先调用现有 `contiguous()`，
现在该物化使用 [通用 stride 内核](tensor-primitives.md) 在输入设备完成；缺少 shaderInt64 的 Vulkan 同样使用设备内核。
OpenCL 程序按上下文和 dtype 缓存，Vulkan pipeline/命令资源按运行时缓存。

默认创建规则仍为 CUDA → OpenCL → Vulkan → CPU。显式指定设备时不回退。
Vulkan 的浮点输入当前仅 Float32；Int64 通过两段 uint32 存储和比较，不要求 shaderInt64 能力。
无 CUDA 构建仍可使用 CPU 及已启用的 portable 后端。

## Int64 Tensor

Int64 支持创建、CPU `from_blob`、`data_ptr<Index>()`、`item<Index>()`、视图、clone、填充、
广播复制与设备/类型转换，可继续将 topk 的 indices 传给 topk。
整数参数的 `full/fill_` 保留完整 Int64 精度，不经过 double。
浮点转 Int64 按零截断；NaN、无穷或越界值在写入前抛出 `out_of_range`，避免未定义的 C++ 转换。
浮点工厂 `randn` 和卷积不接受 Int64。

`PLAMATRIX_USE_FLOAT/DOUBLE` 仅控制两种浮点类型，不关闭 Int64 索引支持。
公开 ScalarType 与 Tensor 符号有增加，下游应与库一起重编译。

## 验证

```bash
cmake --build build --target plamatrix_tensor_tests tensor_topk_example
ctest --test-dir build --output-on-failure -R Topk
```

`test/unit/tensor/topk_test.cpp` 覆盖任意轴、负维度、非连续输入、一般 k、空输出和标量，
以及 1/2/63/64/65/127/128/129/1025 轴长度、NaN/Inf/重复值、完整 Int64 范围和 2^53 以上精确选择。
不可用后端或禁用的浮点类型按测试配置跳过。直接运行 Vulkan 测试时，
设置 `PLAMATRIX_VULKAN_SHADER_DIR` 为本次构建的 `vulkan-shaders` 目录。
