# 编译指南

本文档假设你有一台全新的 Linux 电脑，从零开始搭建编译环境。

## 1. 系统要求

| 组件 | 要求 | 说明 |
|------|------|------|
| 操作系统 | Ubuntu 20.04+ / Debian 11+ / RHEL 9+ | Linux x86_64，其他发行版同理 |
| GCC | 9.0+ | 需要 C++17 支持 |
| CMake | 3.18+ | 构建系统 |
| CUDA Toolkit | 11.0+ | GPU 加速（可选，无 NVIDIA GPU 可跳过） |
| OpenMP | 4.5+ | CPU 多线程（随 GCC 安装，无需额外操作） |
| Google Test | 1.11+ | 单元测试（仅 `-DPLAMATRIX_BUILD_TESTS=ON` 时需要） |

CUDA 构建应让 `CMAKE_CXX_COMPILER` 与 `CMAKE_CUDA_HOST_COMPILER` 使用一致的工具链和系统库；
不要混用 Conda 的旧 sysroot 与系统 GCC 的 CUDA host 编译结果。驻留矩阵视图与克隆测试包含在
`plamatrix_tests`，有限值统计视图测试包含在 `plamatrix_statistics_tests`；CPU-only 构建覆盖
不可用后端的明确报错行为。

---

## 2. 从零搭建 (Ubuntu 24.04)

### 2.1 基础编译工具

```bash
sudo apt update
sudo apt install -y build-essential cmake git
```

验证安装：

```bash
gcc --version    # 需要 9.0+
cmake --version  # 需要 3.18+
```

如果 CMake 版本过低，用官方源升级：

```bash
wget -qO- https://apt.kitware.com/keys/kitware-archive-latest.asc | sudo tee /etc/apt/trusted.gpg.d/kitware.asc
echo "deb https://apt.kitware.com/ubuntu/ $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/kitware.list
sudo apt update && sudo apt install -y cmake
```

### 2.2 NVIDIA 驱动 + CUDA Toolkit

**确认是否有 NVIDIA GPU：**

```bash
lspci | grep -i nvidia
```

如果没有输出，说明没有 NVIDIA GPU，跳到 [2.3 CPU-only 编译](#23-cpu-only-编译无需-nvidia-gpu)。

#### 方式一：通过 apt 安装（推荐）

```bash
# 1. 安装 NVIDIA 驱动 580
sudo apt update
sudo apt install -y nvidia-driver-580
sudo reboot

# 2. 安装 CUDA Toolkit 12.8
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-8

# 3. 添加到 PATH（写入 ~/.bashrc）
echo 'export PATH=/usr/local/cuda-12.8/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

验证 CUDA：

```bash
nvidia-smi           # 应显示 GPU 和 Driver Version: 580.xxx
nvcc --version       # 应显示 CUDA 12.8
```

**如果本机有旧版 CUDA，先清理：**

```bash
# 查看已安装的 CUDA 包
dpkg -l | grep cuda

# 卸载旧版
sudo apt purge -y cuda-toolkit-12-0 'cuda-*'
sudo apt autoremove -y

# 删除残留目录
sudo rm -rf /usr/local/cuda /usr/local/cuda-12.0 /usr/local/cuda-12

# 然后按上面步骤重新安装 12.8
```

#### 方式二：通过 runfile 安装（离线或指定版本）

从 [NVIDIA CUDA Toolkit 下载页](https://developer.nvidia.com/cuda-downloads) 选择对应系统的 runfile，下载后：

```bash
# 先停掉图形界面
sudo systemctl isolate multi-user.target

# 安装（跳过驱动如果已安装）
sudo sh cuda_12.8.0_580.xxx_linux.run --toolkit --silent

# 重启
sudo reboot
```

> **版本对应关系**：驱动 580 最高支持 CUDA 13.0。我们使用 CUDA 12.8（成熟稳定版）。`nvidia-smi` 右上角显示的 "CUDA Version" 是驱动支持的最高 CUDA 版本，不是已安装的 toolkit 版本。

### 2.3 CPU-only 编译（无需 NVIDIA GPU）

如果没有 NVIDIA GPU，PlaMatrix 支持纯 CPU 编译。此时 CUDA 存储/传输桩可让头文件和 CPU 测试正常编译，但 `.cu` 中的 GPU 算法不会构建；业务代码应使用 `Device::CPU` 路径。

```bash
# 只需要基础工具（无需 CUDA）
sudo apt install -y build-essential cmake git

# 编译时关闭 CUDA 支持
git clone https://github.com/guderianXu/plamatrix.git
cd plamatrix
mkdir build && cd build
cmake .. -DPLAMATRIX_WITH_CUDA=OFF -DPLAMATRIX_BUILD_TESTS=ON
cmake --build . -j$(nproc)
```

### 2.4 Google Test（运行测试时需要）

```bash
sudo apt install -y libgtest-dev
cd /usr/src/gtest
sudo cmake CMakeLists.txt
sudo make
sudo cp lib/libgtest*.a /usr/lib
```

或者通过源码编译（需要特定版本时）：

```bash
git clone https://github.com/google/googletest.git -b v1.14.0
cd googletest
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
make -j$(nproc)
sudo make install
```

---

## 3. 编译 PlaMatrix

### 3.1 完整构建（含 GPU + 测试 + 基准测试）

```bash
git clone https://github.com/guderianXu/plamatrix.git
cd plamatrix
mkdir build && cd build
cmake .. -DPLAMATRIX_BUILD_TESTS=ON -DPLAMATRIX_BUILD_BENCHMARKS=ON
cmake --build . -j$(nproc)
```

### 3.2 CMake 选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `PLAMATRIX_WITH_CUDA` | 自动检测 | GPU 加速，无 NVIDIA GPU 设为 `OFF` |
| `PLAMATRIX_CUDA_ARCHITECTURES` | `75;86;89` | CUDA 架构目标。可设为具体值如 `80`(A100)、`86`(RTX3090)、`89`(RTX4090) |
| `PLAMATRIX_WITH_OPENCL` | `ON` | OpenCL 1.2 执行后端，依赖缺失时自动关闭 |
| `PLAMATRIX_WITH_VULKAN` | `OFF` | Vulkan 1.1 Compute 后端；显式开启时需要 Vulkan SDK/loader 与 `glslangValidator` |
| `PLAMATRIX_USE_FLOAT` | `ON` | 启用 `float` (32-bit) 实例化 |
| `PLAMATRIX_USE_DOUBLE` | `ON` | 启用 `double` (64-bit) 实例化 |
| `PLAMATRIX_BUILD_CONTRACT_TEST` | `OFF` | 同时编译三组公开接口，启用单元测试时自动加入 |
| `PLAMATRIX_BUILD_TESTS` | `OFF` | 构建单元测试 (需要 Google Test) |
| `PLAMATRIX_BUILD_BENCHMARKS` | `OFF` | 构建性能基准测试 |

独立顶层构建时仍兼容 `BUILD_TESTS` / `BUILD_BENCHMARKS` 短名；作为 `add_subdirectory()` 子项目集成时应使用 `PLAMATRIX_BUILD_*` 选项。

### 3.4 Vulkan Compute 构建与 OpenCL 对比

Vulkan 后端只使用 Compute API，不需要窗口系统。配置时 GLSL shader 会由
`glslangValidator` 编译成 SPIR-V：

```bash
cmake .. -DPLAMATRIX_WITH_CUDA=OFF -DPLAMATRIX_WITH_OPENCL=ON \
  -DPLAMATRIX_WITH_VULKAN=ON -DPLAMATRIX_BUILD_BENCHMARKS=ON
cmake --build . -j$(nproc)
PLAMATRIX_VULKAN_DEVICE_INDEX=0 ./benchmark/plamatrix_backend_compare 4096
# 多规模大矩阵套件
PLAMATRIX_VULKAN_DEVICE_INDEX=0 ./benchmark/plamatrix_backend_compare --suite
```

对比程序输出 OpenCL/Vulkan 的设备名、实际 CSR 维度和非零元数、迭代次数、初始/最终残差、
端到端 PCG 中位时间、Vulkan 的 `command_submissions`、`command_buffer_recordings`、`gpu_ms`、
`barrier_count`、`spmv_kernel`、`cold_descriptor_set_allocations` 和
`cold_command_buffer_recordings`。这些列用于观察显式 queue submit/fence wait、命令录制复用、GPU 实际
执行时间、实际执行的 buffer 依赖屏障数量以及冷启动 descriptor set 创建数量；OpenCL 当前填 `0`，
不代表它没有内部命令提交。Vulkan 第一阶段只实现 float32 PCG，
结果不代表其他算子（例如 GEMM 或 SVD）的后端性能。Vulkan PCG 的标量递推和收敛状态驻留在
GPU 状态缓冲区，按 `convergenceCheckInterval` 批量提交；`command_submissions` 可用于确认批量边界
带来的同步变化，`command_buffer_recordings` 小于提交数时表示完整迭代批次发生了复用。命令上下文按
buffer 的读写方向记录依赖，只在存在写后读/写冲突时插入屏障；`gpu_ms`
与端到端时间的差值可用于判断瓶颈是否仍在主机提交和 fence wait。
支持 subgroup arithmetic 的设备会在 CSR 平均行长达到 `max(16, subgroupSize / 2)` 时自动使用
subgroup-per-row SpMV；短行 CSR 使用 scalar-per-row 内核。上传、初始残差与容差初始化和首批 PCG
迭代共享一次提交。解向量不超过 64 KiB 时，最终解回读也合并进批次提交；更大向量继续单独下载，
避免在多个收敛批次中重复回读完整结果。
`PLAMATRIX_VULKAN_SPMV=auto|scalar|subgroup|block` 可覆盖自动选择，
其中强制 `subgroup` 在设备不支持时会返回明确错误。
设备常驻的完整 9×9 block CSR 默认用 GPU 构造 block-Jacobi 逆块；
`PLAMATRIX_VULKAN_BLOCK_JACOBI=auto|cpu|gpu` 可覆盖该选择，其中 `gpu` 在条件不满足时返回明确错误。

配置阶段还会试编译 KHR cooperative-matrix shader。试编译成功不代表所选 GPU 一定支持该路径；
运行时还会核对 `VK_KHR_cooperative_matrix`、`VK_KHR_shader_float16_int8`、
`VK_KHR_vulkan_memory_model`、16 位 storage buffer、compute stage、subgroup 大小以及
16×16×16 FP16 输入/FP32 累加规格。可通过
`selectedVulkanCooperativeMatrixCapabilities()` 区分硬件支持和当前构建实际启用状态。

完整的 BA Schur 对比使用 9 维相机块和 3 维点块；下面的命令生成 512 个相机、8192 个点、每点 4 次
观测的确定性法方程，并报告总时间、Schur 装配、线性求解、Vulkan GPU timestamp、命令提交/录制次数
及相对 CPU 解的最大绝对误差：

```bash
./benchmark/plamatrix_schur_backend_benchmark 512 8192 4 7
```

Vulkan Schur 要求所选设备满足上述 cooperative-matrix 能力，且当前只支持显式 opt-in 的 float
混合精度；普通 CSR-PCG 对比仍可在没有 cooperative matrix 的 Vulkan 设备上运行。

除了默认三对角系统，还可以运行更接近 PlaScan 数据形态的场景：

```bash
./benchmark/plamatrix_backend_compare --case stencil2d --sizes 64,128,256
./benchmark/plamatrix_backend_compare --case stencil3d --sizes 16,24,32
./benchmark/plamatrix_backend_compare --case ba_schur --sizes 32,64,128,256
./benchmark/plamatrix_backend_compare --case mvs_visibility --sizes 64,128,256
```

其中 `ba_schur` 的参数是相机数量，每个相机展开为 6 个变量；其它二维/三维场景的参数是网格边长。
内置 BA/MVS 场景是保持实际稀疏拓扑、不规则行长度和正定数值性质的确定性合成数据，并使用非均匀右端项
避免全 1 向量形成过于容易的特征方向。对真实工程数据，
将已经完成 LM damping 的 BA Schur 或 MVS CSR 导出为 MatrixMarket coordinate real general/symmetric
文件，然后运行：

```bash
./benchmark/plamatrix_backend_compare --matrix-market /path/to/real_schur.mtx
```

PlaScan 当前 MVS 主链不持久化 CSR 文件，所以 `mvs_visibility` 是可重复的拓扑代理；真实 MVS CSR
应通过 MatrixMarket 入口接入。

`--suite` 会运行上述五类场景的代表性规模；`cold_ms` 包含首次 shader/工作区路径，
`warm_median_ms` 是复用工作区后的端到端 PCG 时间。

### 3.3 常用构建组合

```bash
# 仅核心库（无测试、无 benchmark，最简构建）
cmake .. && cmake --build . -j$(nproc)

# CPU-only 版本
cmake .. -DPLAMATRIX_WITH_CUDA=OFF -DPLAMATRIX_WITH_OPENCL=OFF -DPLAMATRIX_WITH_VULKAN=OFF && cmake --build . -j$(nproc)

# CPU 线性代数始终使用自包含的原生实现
cmake .. -DPLAMATRIX_WITH_CUDA=OFF

# 开发模式（测试 + benchmark）
cmake .. -DPLAMATRIX_BUILD_TESTS=ON -DPLAMATRIX_BUILD_BENCHMARKS=ON && cmake --build . -j$(nproc)

# 生产安装
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build . -j$(nproc)
sudo cmake --install .
```

---

## 4. 验证

### 运行测试

```bash
cd build
./test/plamatrix_tests
```

默认 CUDA 构建会运行 CUDA 与 CPU/GPU 一致性测试；CPU-only 构建会跳过 GPU 专属用例并运行 no-CUDA stub 回归。

### 运行基准测试

```bash
# 快速 smoke：适合日常回归
./benchmark/plamatrix_benchmark --mode cpu --size smoke

# CPU 对比（串行 vs 多线程）
./benchmark/plamatrix_benchmark --mode cpu --size small

# 只跑指定 case
./benchmark/plamatrix_benchmark --mode all --size small --case gemm,covariance

# 完整对比（CPU + GPU）
./benchmark/plamatrix_benchmark --mode all --size small --output report.md
```

### Eigen 5 对照验证

安装 Eigen 5.0 或更新版本后，可打开仅供测试和 benchmark 使用的对照依赖：

```bash
cmake -S . -B build/eigen-reference \
  -DCMAKE_BUILD_TYPE=Release \
  -DPLAMATRIX_WITH_CUDA=OFF \
  -DPLAMATRIX_WITH_OPENCL=OFF \
  -DPLAMATRIX_WITH_VULKAN=OFF \
  -DPLAMATRIX_BUILD_TESTS=ON \
  -DPLAMATRIX_BUILD_BENCHMARKS=ON \
  -DPLAMATRIX_WITH_EIGEN_REFERENCE=ON
cmake --build build/eigen-reference --parallel
ctest --test-dir build/eigen-reference --output-on-failure -R EigenReference
./build/eigen-reference/benchmark/plamatrix_eigen_compare --size 256 --trials 11
```

若 Eigen 没有安装 CMake package，可额外传入
`-DPLAMATRIX_EIGEN3_INCLUDE_DIR=/path/to/eigen`。CI 或干净环境也可以传入
`-DPLAMATRIX_FETCH_EIGEN_REFERENCE=ON`，由 CMake 下载经过 SHA-256 校验的 Eigen 5.0.1 源码；
该选项会自动启用 `PLAMATRIX_WITH_EIGEN_REFERENCE`，且只用于测试和 benchmark。
配置阶段会检查 Eigen 的语义化主版本以及
`reshaped()`、`canonicalEulerAngles()`；较旧头文件会直接给出错误。该选项不会改变 PlaMatrix 的
公开链接接口或安装包依赖。

### 安装到系统

```bash
sudo cmake --install build --prefix /usr/local
```

安装后目录结构：

```
/usr/local/
├── include/plamatrix/   # 头文件
├── lib/libplamatrix.a   # 静态库
└── lib/cmake/plamatrix/ # CMake 包配置
```

公开数值入口为 `<plamatrix/plamatrix.h>`。后端集成使用随包安装的 [`<plamatrix/backend/v1/...>`](api/backend-contract.md) 头文件。三维向量使用 `Vector3f`/`Vector3d`，旧 `Vec3` 类型和旧头文件路径已删除。启用的 CUDA、OpenCL、Vulkan 链接依赖由包配置自动查找。

其他项目通过 `find_package(plamatrix)` 即可引用。

---

## 5. 常见问题

### CMake 找不到 CUDA

```
CMake Error: Could not find a package configuration file for "CUDAToolkit"
```

**解决**：CUDA 未安装或未加入 PATH。

```bash
export PATH=/usr/local/cuda/bin:$PATH
# 或
cmake .. -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

### Google Test not found

**解决**：按 [2.4 节](#24-google-test运行测试时需要) 安装，或者不构建测试：

```bash
cmake .. -DPLAMATRIX_BUILD_TESTS=OFF
```

### POSIX memalign not supported（macOS）

macOS 使用 `malloc` 而不是 `posix_memalign`。在 `allocator.h` 中将 `posix_memalign` 替换为 `aligned_alloc`，或使用 Linux 环境。

### 编译时 OOM（内存不足）

大规模矩阵实例化时编译消耗内存。减少并行编译线程：

```bash
cmake --build . -j2  # 只用 2 线程
```

### GPU 基准测试报 "CUDA not available"

确认驱动已加载：

```bash
nvidia-smi          # 检查驱动状态
ls /dev/nvidia*     # 检查设备节点
```

### 运行时 OpenMP 库冲突

如果看到 `libgomp.so.1 may be hidden` 警告，设置 `LD_LIBRARY_PATH` 排除 anaconda 路径：

```bash
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

## Tensor

Tensor 随 `plamatrix::plamatrix` 一起编译和安装。使用方显式包含
`<plamatrix/tensor.h>`，按需引入 `<plamatrix/linalg.h>` 和 `<plamatrix/nn/functional.h>`。
仅使用 CPU 时，单独配置构建目录并关闭 `PLAMATRIX_WITH_CUDA` 和 `PLAMATRIX_WITH_OPENCL`。

### 安装包能力和最低版本

旧版 1.1.1 同时存在带 Tensor 和不带 Tensor 的提交。要求版本和组件可由 CMake 自动检查时，
最低版本为 1.2.0。源代码集成使用 `add_subdirectory` 和相同目标。
以下示例适用于同时需要两种精度的 CUDA 下游。只使用矩阵的程序可省略组件列表。

```cmake
find_package(plamatrix 1.2 CONFIG REQUIRED COMPONENTS Matrix BackendV1 Tensor CUDA Float32 Float64)
target_link_libraries(my_app PRIVATE plamatrix::plamatrix)
```

| 组件 | 由安装包确认的能力 |
|---|---|
| Matrix | C++17 稠密、稀疏矩阵及求解器，入口为 `<plamatrix/plamatrix.h>` |
| BackendV1 | 独立的 [v1 设备与数值原语](api/backend-contract.md) |
| Tensor | [形状、视图、算术、索引、归约、矩阵乘法和求解](api/tensor-primitives.md)，以及选择、卷积和异步接口 |
| CUDA、OpenCL、Vulkan | 编译了相应后端。运行时还须探测设备和 dtype，各后端算子范围不同 |
| Float32、Float64 | 启用了对应浮点类型。两者不能同时关闭，只启用 Float64 时 Tensor 工厂和设备探测默认使用 Float64 |

安装包的组件声明不保证机器有可用设备。运行时用 `plamatrix::isAvailable(device, dtype)` 检查。
Vulkan 的稠密浮点路径要求 Float32，OpenCL 的 Float64 取决于设备能力。
PlaCV、PlaMatch 的 CUDA 联测需要相同工具链、CUDA 架构和双精度支持，升级后请重新链接。
不保证跨版本二进制兼容。

### 构建矩阵和发布核对

在 PlaMatrix 根目录使用 Python 3、CMake、Ninja 和已初始化的编译环境。脚本默认单路构建，
`--jobs` 可指定并行度。每次使用独立目录，执行源码测试，安装到临时目录，移动安装前缀，
然后在新工程用 `find_package` 重编[同一个翻译单元](../test/consumer/contract.cpp)并复验。
测试要求指定设备执行计算。没有对应 SDK、编译器、运行时或设备时命令失败。
脚本不依赖 GoogleTest。完整单元测试另按第 4 节执行。

```bash
# 日常验证
python tools/verify_build.py cpu
python tools/verify_build.py cuda -DCMAKE_CUDA_ARCHITECTURES=native

# 定期验证和发布前检查
python tools/verify_build.py float32
python tools/verify_build.py float64
python tools/verify_build.py cuda-opencl
python tools/verify_build.py portable
python -B tools/test_check_release.py
python tools/check_release.py ../plalibs-checkout --require-clean --tested "PlaCV and PlaMatch Release CUDA" > release.json
```

`portable` 同时开启 OpenCL 和 Vulkan，也可分别使用 `opencl` 和 `vulkan`。
Vulkan 构建需要支持所用扩展头文件的 SDK 以及 `glslangValidator`。
SPIR-V 随库嵌入，调试时可将 `PLAMATRIX_VULKAN_SHADER_DIR` 指向同一版本的外部模块目录。
Vulkan 测试同时覆盖原生选择和禁用 shaderInt64 的路径。CPU 和独立 CUDA 配置会额外测试
`CUDA_VISIBLE_DEVICES=-1`，核对自动选择 CPU 和显式 CUDA 请求失败。无 GPU 主机可直接执行
`cpu` 配置。具有工具链但无可见显卡时，可手动构建 CUDA 配置并只运行 `PlaMatrix.Contract.no-device`，
配置时传入 `-DPLAMATRIX_BUILD_CONTRACT_TEST=ON -DPLAMATRIX_CONTRACT_DEVICES=no-device`，同时关闭 OpenCL 和 Vulkan。

发布核对以独立仓库根树与合集的 `plamatrix/` 子树为准。默认比较两边 HEAD，也可传
`--revision` 和 `--collection-revision` 指定提交。报告记录两个提交、树、工作区状态及
`--tested` 提供的下游配置，测试须独立执行。返回码 0 表示相符，1 表示树不同或要求干净时
存在未提交改动，2 表示无法核对。该工具不会更新仓库。

### 用同一份 CUDA 安装包验证 PlaCV 和 PlaMatch

从包含四个库源码目录的父目录运行以下 PowerShell 命令。示例使用 Ninja、CMake 3.24 或更新版本、
CUDA Toolkit、可被 CMake 找到的 GoogleTest 和支持 C++20 的下游编译器。
`native` 选择本机 GPU 架构，交叉编译时应改成目标架构编号。
保留默认的 Float32 和 Float64 支持，PlaCV 的 GPU 测试需要双精度。

```powershell
$prefix = Join-Path $PWD 'plamatrix/build-cuda/install'
$pm = Join-Path $prefix 'lib/cmake/plamatrix'
cmake -S plamatrix -B plamatrix/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DPLAMATRIX_WITH_CUDA=ON -DPLAMATRIX_WITH_OPENCL=OFF -DCMAKE_CUDA_ARCHITECTURES=native -DPLAMATRIX_BUILD_TESTS=ON
cmake --build plamatrix/build-cuda --parallel 2
ctest --test-dir plamatrix/build-cuda --output-on-failure
cmake --install plamatrix/build-cuda --prefix "$prefix"

cmake -S platest -B placv/tmp/tasks/tensor/platest -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build placv/tmp/tasks/tensor/platest
cmake --install placv/tmp/tasks/tensor/platest --prefix "$prefix"
cmake -S placv -B placv/tmp/tasks/tensor/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DPLACV_WITH_CUDA=ON -DPLACV_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native "-Dplamatrix_DIR=$pm" "-Dplatest_DIR=$prefix/lib/cmake/platest"
cmake --build placv/tmp/tasks/tensor/gpu --parallel 2
ctest --test-dir placv/tmp/tasks/tensor/gpu --output-on-failure

cmake -S plamatch -B plamatch/build/tensor -G Ninja -DCMAKE_BUILD_TYPE=Release -DPLAMATCH_WITH_PLAMATRIX=ON -DPLAMATCH_BUILD_TESTS=ON -DPLAMATCH_TEST_REQUIRE_GPU=ON -DPLAMATCH_BUILD_BENCHMARKS=ON "-Dplamatrix_DIR=$pm"
cmake --build plamatch/build/tensor --parallel 2
ctest --test-dir plamatch/build/tensor -V
./plamatch/build/tensor/plamatch_tensor_diagnostics --mode stability --iterations 3 --size 96 --require-cuda --output-dir plamatch/build/tensor/stability
```

核对 `placv.Legacy.gpu` 通过，PlaMatch 的 Tensor 集成、分阶段和后处理测试应使用
`--require-gpu`，设备日志应显示 `plamatrix:cuda:<设备编号>`。最后一条命令单独检查 HCT 和 SIFT
多轮结果的一致性。如需同时运行 PlaMatch 的三项编解码测试，配置时将
`PLAMATCH_TEST_PYTHON` 指向已安装 Pillow、NumPy 和 tifffile 的 Python 解释器。

### Tensor 数值与视图回归

从仓库根目录对已启用测试的构建执行以下命令，按实际配置替换构建目录。
`TensorBoundary` 覆盖带缩放的混合类型加减、余数、正负零、不同 CPU 舍入模式和空视图。
核对目标后端实际运行的测试，未编译或不可用的后端会跳过。

```bash
ctest --test-dir build-cuda -R TensorBoundary --output-on-failure
ctest --test-dir build-portable -R 'TensorBoundary|TensorVulkanNoInt64' --output-on-failure
```

### Tensor 排序与扫描基准

配置 PlaMatrix 时开启 `PLAMATRIX_BUILD_BENCHMARKS=ON`，再构建
`cmake --build build --target plamatrix_ordering_benchmark`。
运行 `./build/benchmark/plamatrix_ordering_benchmark cpu` 或把最后一个参数改为 `cuda`。
显式要求 CUDA 时，缺少设备会返回错误。基准使用固定种子，输入预先驻留在目标设备，
每项预热 3 次后统计 31 次同步调用的中位数和 P95，单位为微秒。
输出包含 Top-K、排序索引、前缀和、前缀最大值和中位数。

### CUDA 常驻 PCG 基准

启用 CUDA、双精度和 `PLAMATRIX_BUILD_BENCHMARKS` 后执行

```bash
cmake --build build --target plamatrix_resident_pcg_benchmark
./build/benchmark/plamatrix_resident_pcg_benchmark
```

基准在 0 号卡上求解 4096 阶对称三对角系统。矩阵和右端预先上传，初值每次清零。
预热两次后统计 15 次同步求解的中位数和 P95（毫秒），计时之外逐行重算真实残差。
检查 `ResidentCudaPcg.*`、`BlockSchurAcceleratedTest.Cuda*` 和 `TensorCudaPool.*` 测试，
双卡交替测试需至少两张可见 CUDA 卡。

### 批量线性代数基准

同时开启 `PLAMATRIX_BUILD_BENCHMARKS`、`PLAMATRIX_USE_FLOAT` 和 `PLAMATRIX_USE_DOUBLE` 后运行

```bash
cmake --build build --target plamatrix_tensor_linalg_benchmark
./build/benchmark/plamatrix_tensor_linalg_benchmark cpu
./build/benchmark/plamatrix_tensor_linalg_benchmark cuda
./build/benchmark/plamatrix_tensor_linalg_benchmark decomp
```

`cpu` 测量 Float32 批量乘法与求解，`cuda` 测量 Float32 求解，`decomp` 测量 CUDA Float64 完整 QR 和对称特征值。
后两种模式需要 CUDA 设备。输入预先驻留，预热 3 次后统计 31 次同步调用，CSV 给出中位数和 P95（微秒）。
`shared` 表示广播单个左操作数。CPU 对比时固定 `OMP_NUM_THREADS`。用
`plamatrix_tensor_tests --gtest_filter=*TensorLinalgBatch*` 和
`plamatrix_tests --gtest_filter=QR.*:Eigh.*` 核验数值与输出形状。

### 距离、批处理和异步传输

沿用上面的构建目录，在四个库的父目录中执行。CPU-only 构建会跳过 CUDA 专项。
在 GPU 机器上检查测试输出，确保没有跳过 CUDA 用例。示例见
[双向最近邻](examples/tensor-distance.cpp)，接口契约见 [TensorStream](api/tensor-distance.md)。

```powershell
./plamatrix/build-cuda/test/plamatrix_tensor_tests --gtest_filter="*Distance*:*TensorBatch*:*TensorRange*"
./plamatch/build/tensor/plamatch_matching_benchmark hct-gpu 7 plamatch/build/tensor/hct.csv
./plamatch/build/tensor/plamatch_matching_benchmark sift-gpu 7 plamatch/build/tensor/sift.csv
```

后两条命令要求包含对应基准模式的 PlaMatch。每组图像的第 0 次为预热，
其余 7 次为匹配计时，特征提取在计时区间外。输出文件包含最后一轮的匹配行，可用于逐行比较。

### 验证 GPU 影像交接

使用带有 `placv/tensor.h` 和 `plamatch/tensor.h` 的配套版本。
在上述 CUDA 配置和构建完成后，从同一父目录安装并运行下游的独立测试。
两个库和测试都要链接同一个 PlaMatrix 安装包。

```powershell
cmake --install placv/tmp/tasks/tensor/gpu --prefix "$prefix"
cmake --install plamatch/build/tensor --prefix "$prefix"
cmake -S plamatch/tests/placv_interop -B placv/tmp/tasks/tensor/interop -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build placv/tmp/tasks/tensor/interop --parallel 1
ctest --test-dir placv/tmp/tasks/tensor/interop -V
```

联测强制使用 CUDA，缺少设备时失败。它对比主机中转与直接共享两条路径的特征和匹配记录。
范围检查的单测可单独使用 `--gtest_filter="*TensorRange*"` 运行。

## CUDA Tensor 分配和融合回归

在 CUDA 测试构建下运行 `ctest --test-dir build-cuda -R TensorCudaSynchronousAllocations --output-on-failure`。
该用例以独立进程设置 `PLAMATRIX_TENSOR_SYNC_ALLOCATIONS=1` 和 `PLAMATRIX_TENSOR_EXACT_CACHE=1`，
分别恢复分配后立即等待和按原始容量分配。两个开关可单独使用，须在进程第一次创建 Tensor 池前设置。
默认路径可运行 `plamatrix_tensor_tests --gtest_filter="*TensorBatch*:*BlockExtrema*:*TensorCudaCache*"`。
关闭 CUDA 的构建仍可运行 CPU 批量图和按块极值测试。
