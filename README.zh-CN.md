# InfiniTrain Backends — 海光 DCU

[English](README.md) | 简体中文

本分支为 [InfiniTrain](https://github.com/InfiniTensor/InfiniTrain) 提供独立的海光 DCU 后端。海光 DTK/HIP 集成、设备运行时、算子和可选集合通信均由本仓库维护，并通过 InfiniTrain 的 `PrivateUse1` 扩展接口接入。

框架依赖固定为 InfiniTrain **v0.7.0**，提交号为 `c90338ceb2dc528816bf78c422f1f5483f2be1ae`。海光适配隔离在 `backends/dcu` 下；本分支的构建选择器接受 `hygon`，并兼容旧名称 `dcu`。

## 支持的后端

| 后端 | 运行时与库 | 集合通信 | 模型示例 |
| --- | --- | --- | --- |
| 海光 DCU（BW 系列） | DTK、HIP、hipBLAS、hipCUB | RCCL（可选） | FM9G4B-V、GPT-2、LLaMA 3、Mixtral |

C++ 训练运行时不链接 LibTorch。CMake 配置阶段使用 Python 3.9 或更高版本校验固定源码。权重转换和验收建议使用 Python 3.10 或更高版本。部分权重转换、参考模型运行和可选的多进程启动方式需要 PyTorch。

GPT-2 与 LLaMA 3 已完成真实权重训练，并记录了同一首批输入上的 FP32 参考 Loss。Mixtral 示例使用 TinyMixtral，支持单卡、数据并行和专家并行。本次验证范围不含完整 Mixtral-8x7B。

## 通用依赖

- Linux
- CMake 3.28 或更新版本
- 支持子模块的 Git；使用完整离线源码包时可不联网初始化
- Python 3.9 或更新版本，用于固定源码版本校验
- 与海光 DTK 兼容且支持 C++20 原生 `<format>` 的编译器（`hipcc`；使用 libstdc++ 时需要 GCC 13 或更新版本）
- 海光 DTK HIP runtime、hipBLAS、hipCUB，以及 InfiniTrain 所需的 CPU 侧依赖
- 多卡集合通信需要与 DTK 配套的 RCCL

目标机器必须安装兼容的海光 DCU 和驱动/运行时。SDK 和模型权重需单独安装，不随仓库分发。SDK 配置和支持的 DTK 组合见[海光后端指南](backends/dcu/README.md)。

## 构建选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `INFINITRAIN_BACKEND` | `hygon` | 选择本分支的海光后端；`dcu` 为兼容别名。 |
| `INFINITRAIN_SOURCE_DIR` | `third_party/InfiniTrain` | InfiniTrain 源码目录，必须与固定的 v0.7.0 提交及源码快照一致。 |
| `INFINITRAIN_BACKENDS_BUILD_EXAMPLES` | 构建时为 `ON` | 构建启用所选后端的 InfiniTrain 示例。 |
| `BUILD_TEST` | `OFF` | 启用 InfiniTrain 和后端测试。 |
| `DCU_PATH` | `$DTK_PATH`，否则 `/opt/dtk` | 海光 DTK SDK 根目录。 |
| `DCU_ARCH` | SDK/编译器默认值 | HIP offload 架构，例如 BW1000 对应 `gfx936`。目标设备已知时建议显式指定。 |
| `INFINITRAIN_DCU_WITH_RCCL` | `OFF` | 启用 RCCL 集成和多卡通信测试。 |
| `INFINITRAIN_DCU_TEST_EIGHT_RANKS` | `OFF` | 在启用 RCCL 和测试时，增加八卡单进程和多进程通信检查。 |
| `USE_CUDA` | 必须为 `OFF` | PrivateUse1 构建不支持 CUDA 模式。不同后端或配置应使用独立构建目录。 |

根目录 CMake 会在启用 C++ 之前选择 `hipcc` 并初始化厂商 SDK。若通过 `add_subdirectory()` 嵌入父工程，需在父工程首次调用 `project(... LANGUAGES CXX)` 前选择海光编译器。完整 SDK 环境变量和构建命令见后端指南。

在包含海光后端的仓库根目录执行以下命令。先将 `DTK_PATH` 设为本机 DTK 26.04.1 的实际安装目录。

```bash
bash scripts/bootstrap_infinitrain.sh

: "${DTK_PATH:?Set DTK_PATH to the installed DTK 26.04.1 root}"
export DTK_PATH
export TMPDIR="$PWD/build-hygon-26.04.1/tmp"
mkdir -p "$TMPDIR"
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH ROCM_PATH HIP_PATH HIP_CLANG_PATH
source "${DTK_PATH}/env.sh"
export HIP_CLANG_PATH="${DTK_PATH}/llvm/bin"
cmake -S . -B build-hygon-26.04.1 \
  -DINFINITRAIN_BACKEND=hygon \
  -DDCU_PATH="$DTK_PATH" -DDCU_ARCH=gfx936 \
  -DINFINITRAIN_DCU_WITH_RCCL=OFF \
  -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON \
  -DUSE_CUDA=OFF -DBUILD_TEST=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-hygon-26.04.1 -j 8
ctest --test-dir build-hygon-26.04.1 -L dcu --output-on-failure -j 1
```

## 架构

```text
cmake/select_hygon_backend.cmake   在 project() 前选择海光后端
backends/dcu/
  cmake/                          DTK 编译器和 SDK 配置
  include/                        后端注册公共接口
  src/backend.cc                  PrivateUse1 后端注册
  src/runtime/                    设备、流、事件和内存分配集成
  src/kernels/                    HIP 与 hipBLAS 算子
  src/ccl/                        可选 RCCL 集成
  examples/                       FM9G4B-V 代码及上游示例适配
  scripts/                        权重转换、数据准备和运行脚本
  tests/                          DCU 运行时和通信测试
third_party/InfiniTrain/          固定版本、未修改的 InfiniTrain v0.7.0 源码
```

后端通过 `PrivateUse1` 注册，运行时设备名为 `dcu`。海光专用实现与依赖位于 `backends/dcu`；固定版本的 InfiniTrain 保持独立，作为第三方依赖使用。单个进程只能注册一个 `PrivateUse1` 后端。

## 验证情况

BW1000（gfx936）在 DTK 26.04.1 下完成独立构建。关闭 RCCL 时通过 19 项 CTest，开启 RCCL 和八卡测试时通过 24 项。

| 模型 | 验证配置 | 结果 |
|---|---|---|
| FM9G4B-V | BF16，单卡和单机八卡各 20 步 | 相对 PyTorch 的最大 Loss 绝对误差分别为 0.040289 和 0.007164，阈值 0.05 |
| GPT-2 124M | 真实权重，单卡 FP32 | 首步 Loss 绝对误差 1.44e-6 |
| LLaMA 3 8B Instruct | 真实权重，双卡 TP=2，FP32 | 首步 Loss 绝对误差 6.83e-6 |
| TinyMixtral | 32 层单卡、2 层八卡 DDP 和 EP，FP32 各 3 步 | 前向、梯度和更新后的权重均通过 PyTorch 对照 |

参见[硬件验收与复现命令](backends/dcu/VALIDATION.md)、[模型训练示例](backends/dcu/MODEL_EXAMPLES.md)和[后端指南](backends/dcu/README.md)。

## 许可证

InfiniTrain Backends 使用 [MIT 许可证](LICENSE)。
