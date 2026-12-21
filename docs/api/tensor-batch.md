# 受限 Tensor 批量执行

`<plamatrix/tensor.h>` 或 `<plamatrix/tensor/batch.h>` 提供 `TensorBatch`、
`TensorBatchValue`、`TensorBatchJob` 和 `TensorBatchCancelled`。
普通 Tensor 运算仍在返回前完成。批量接口把算术、比较和条件选择排入私有 CUDA 流，
也可调用 `graph.submit(outputs, stream)` 复用同一设备上的 [TensorStream](tensor-distance.md)。
复用流时每个任务单独记录完成事件。

```cpp
plamatrix::TensorBatch graph;
auto x = graph.input(input);
auto scale = graph.input(coefficient);
auto y = graph.add(x, x);
auto job = graph.submit({graph.mul(y, scale), y});
auto outputs = job.wait();
```

完整示例：[tensor-batch.cpp](../examples/tensor-batch.cpp)。

## 支持范围与内存

- 所有输入必须在同一实际设备上、dtype 相同；支持 CPU/CUDA 的 Float32/Float64。
- 支持数值运算 `add(a,b)`、`sub(a,b)`、`mul(a,b)`。比较 `lt(a,b)` 和 `ne(a,b)` 生成 Bool 掩码，
  可以直接请求掩码，也可用 `where(mask,a,b)` 在两个数值分支中按元素选择。掩码必须来自本图的比较，
  不能参与数值运算。浮点 NaN 与自身比较时 lt 为假、ne 为真。
- CUDA 将连续且输出元素数相同的最多 8 条命令合成一次启动。乘加仍逐步舍入。
  只被下一条使用的值可以直接传递。请求的输出、跨组依赖和较晚读取的分支会保留写入。
  非标量形状必须一致；`numel()==1` 的输入作为整个张量的标量，输出保持另一操作数的形状。
  两个单元素操作数按通常广播决定形状。
- 输入可为非连续或非零偏移视图，提交时在原设备整理并复制；无隐式 dtype 提升、原地写入或任意广播。
  OpenCL/Vulkan 输入明确抛出 `invalid_argument`。
- 每图最多 64 条命令、128 个输入/中间节点。默认逻辑数据预算为 64 MiB，可通过构造参数修改。
  预算包含每个输入快照和所有中间/输出元素；不包含调用方原始存储、分配对齐、设备上下文和分配器缓存。
  掩码按输入浮点宽度保守计费。数值与 Bool 视图分别共享存储，保留任一输出会保留对应的存储。
  同类型、等元素数且已结束最后一次读取的槽位可复用。指定输出在整个任务中保留。
- 图可重复提交，任务之间不共享可写缓冲。每次提交都有独立快照和 arena；调用方控制在途任务数量。
  Builder 保留输入 Tensor 句柄直到自身销毁；预算不限制整个进程的在途任务总内存。

## 完成、寿命和取消

`input()` 记录 Tensor 句柄，`submit()` 读取**提交当时**的值并同步完成快照。
提交期间调用方不得并发修改输入或其别名；返回后可立即覆盖/释放原输入并销毁 Builder。
`from_blob` 的借用缓冲也须保持有效，直到 `submit()` 完成快照并返回。
CUDA 连续输入的快照在生产流上依次复制，统一等待后交给任务流。非连续输入先整理。
CPU 在 `submit()` 内完成，CUDA 返回后可能仍在执行。分配和快照仍有同步成本，因此 `submit()` 不承诺无阻塞。

`TensorBatchValue` 只能用于原图，不能转成 Tensor 或作为普通算子输入。
`wait()` 等待设备完成，按提交请求顺序返回 Tensor；`ready()` 只查询完成，不开放结果。
输出可在 `wait()` 返回后传给普通 Tensor 运算和其他原生流。
重复 `wait()` 返回共享存储的同一组结果，调用方自行协调对这些结果的并发写入。

`cancel()` 是逻辑取消，不抢占已提交的 kernel。第一次结果交付前可接受取消；成功交付后返回 false。
即使设备已完成，只要尚未交付，仍可取消。接受取消后 `wait()` 先等待全部已提交工作，再抛出
`TensorBatchCancelled`，不返回结果。取消本身不立即回收缓冲；句柄保留结果存储直到销毁。

任务是 move-only。句柄析构和覆盖已有任务的 move assignment 会等待在途工作，且不抛异常；
需要观察失败必须显式调用 `wait()`。无论成功、取消或失败，资源都在完成等待之后才能回收。
CUDA 流/事件创建、部分 launch 或事件记录失败时，也先清理在途工作再释放其输入。

同一任务的 `ready()`、`cancel()`、`wait()` 可并发调用。取消与交付使用一个原子边界：
竞争胜出的取消使所有等待者得到取消；交付先发生则后续取消失败。
移动/销毁任务对象以及 Builder 操作需要调用方外部同步。

## 异常与数值

形状、dtype、设备、外来/失效 token、命令/预算限制在提交前检查。
非法参数抛出 `invalid_argument`，资源上限抛出 `length_error`，元素计数溢出抛出 `overflow_error`；
提交准备阶段的分配/快照错误直接由 `submit()` 抛出。
启动或完成错误通过 `wait()` 传播并在重复等待时重新抛出；执行错误优先于逻辑取消。
`ready()` 的 CUDA 查询错误直接抛出，调用方仍须等待或销毁句柄以完成资源清理。
默认构造或移出后的任务 `ready()/cancel()` 为 false，`wait()` 抛出 `logic_error`。

每条命令按原 dtype 分别舍入。融合保留加、减、乘的求值顺序，不跨命令合并为 FMA。
NaN、有符号零和次正规数沿用对应设备浮点语义，不承诺 NaN payload 跨设备一致。
该接口不提供 `sum`、`matmul` 或任意回调的顺序保证；显式顺序归约使用 `ordered_sum`。

## 验证

`test/unit/tensor/batch_test.cpp` 覆盖 CPU/CUDA 两种浮点类型、输入快照、视图、重复提交、
多个在途任务、取消/交付竞争、异常优先级和析构等待；内部故障注入检查完成前缓冲仍存活。

```powershell
cmake --build build --target plamatrix_tensor_tests
.\build\test\plamatrix_tensor_tests.exe --gtest_filter=*TensorBatch*
```
