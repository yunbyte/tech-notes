# 端侧执行引擎分类清单

本文按平台覆盖、模型文件格式与模型架构三个维度盘点端侧执行引擎。引擎要满足哪些条件才算支持一个模型的讨论见 [边缘 AI 生态](edge-ai-ecosystem.md)。文中信息截至 2026 年 12 月。

## 目录

- [1. 按平台覆盖划分](#1-按平台覆盖划分)
- [2. 按模型文件格式划分](#2-按模型文件格式划分)
- [3. 按模型架构划分](#3-按模型架构划分)

## 1. 按平台覆盖划分

平台覆盖是一条谱系，一端是桌面、移动、浏览器与嵌入式都有官方支持的引擎，另一端只运行在自家芯片上。跨度决定了同一份引擎资产能服务多少种设备。三张表的硬件后端一栏只列官方文档写明的后端，数据形态一栏按接口进出区分为张量、文本与任务级三种。

### 覆盖面最宽的引擎

桌面与移动端都有官方支持，多数还覆盖浏览器或嵌入式设备：

| 引擎 | 数据形态 | 操作系统 | 硬件后端 | 许可证 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 张量 | Windows、Linux、macOS、Android、iOS，另有 Web 版和树莓派部署教程 | 以执行提供者接入：CUDA、TensorRT、OpenVINO、oneDNN、DirectML、QNN、NNAPI、Core ML、XNNPACK、ROCm、MIGraphX、Vitis AI、WebGPU；社区维护的有 Arm ACL、Arm NN、TVM、Rockchip RKNPU 和华为 CANN | MIT | 官方称同一套接口可用于不同的硬件加速平台 |
| [LiteRT](https://github.com/google-ai-edge/LiteRT) | 张量 | Android、iOS、Linux、macOS、Windows、Web、IoT | CPU 走 XNNPACK；GPU 走 OpenCL、OpenGL、Metal 和 WebGPU；NPU 有 Broadcom、Google Tensor、Intel、MediaTek、Qualcomm 和 S.LSI | Apache 2.0 | TensorFlow Lite 的后继，以 6 至 8 周为稳定版本的发布节奏；平台表中 Apple 的 ANE、WebNN 和树莓派标注为即将推出 |
| [ExecuTorch](https://github.com/pytorch/executorch) | 张量 | Android、iOS 与 iPadOS、macOS、Linux、Windows；浏览器版本为实验性；另有 Zephyr、Arduino 等嵌入式环境 | CPU 走 XNNPACK；GPU 走 Vulkan、CUDA、Metal 和 WebGPU；加速器有 Qualcomm、MediaTek、Arm VGF、Samsung Exynos、Core ML、Arm Ethos-U、NXP eIQ Neutron 和 Cadence DSP | BSD | 从 torch.export 出发；可以只链接用到的算子内核来缩小体积 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | 任务级（图片、音频帧与文本直接进出，前后处理内置） | Android、iOS、Web，另有 Python、C++ 和 Flutter | 任务在 CPU 或 GPU 上执行，底层是 LiteRT | Apache 2.0 | 按任务提供现成模型和前后处理；Tasks API 会向 Google 发送性能与使用指标 |
| [NCNN](https://github.com/Tencent/ncnn) | 张量 | Linux、Windows、macOS、Android、iOS、鸿蒙、watchOS、tvOS、visionOS、WebAssembly 和 QNX，另有海思、全志 D1、龙芯等平台的交叉编译指南 | CPU 覆盖 x86、ARM、RISC-V、MIPS、PowerPC 和 LoongArch；GPU 为 Vulkan | BSD 3-Clause | 无第三方运行时依赖，纯 C++ 实现并带 C API 和 Python 绑定；支持 fp16 和 int8 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 张量与文本，按任务而定（识别进出采样点，合成进出文本） | Android、WearOS、iOS、鸿蒙、Windows、macOS、Linux 和 openKylin，另有 WebAssembly 与 NodeJS | CPU 覆盖 x86、32 位与 64 位 ARM、RISC-V，Jetson 上可用 CPU 和 GPU；NPU 有瑞芯微 RKNN、Qualcomm QNN、昇腾、Axera，以及经 OpenVINO 接入的 Intel NPU | Apache 2.0 | 只做语音类任务；12 种编程语言绑定，另有 Flutter 与 Tauri 框架 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 文本（多模态另有图片输入） | Linux、Windows、macOS、Android、iOS，XCFramework 另含 visionOS 和 tvOS | CPU 覆盖 x86 和 ARM，可选用 Arm KleidiAI 加速；GPU 有 CUDA、Vulkan、Metal、SYCL、HIP、OpenCL 和 MUSA；昇腾走 CANN，Intel 的 GPU 与 NPU 走 OpenVINO，骁龙平台有 Hexagon 后端 | MIT | 2026 年 11 月发布 v1.0.0，约定公开 C 接口的破坏性变更只在主版本号中体现；后端可以编成动态库在运行时加载 |
| [MLC-LLM](https://github.com/mlc-ai/mlc-llm) | 文本 | Linux、Windows、macOS、Web 浏览器、iOS 与 iPadOS、Android | AMD GPU（Vulkan、ROCm）、NVIDIA GPU（Vulkan、CUDA）、Apple GPU（Metal）、Intel GPU（Vulkan）、Adreno 与 Mali GPU（OpenCL）以及 WebGPU | Apache 2.0 | 编译式的语言模型引擎，自带 OpenAI 兼容接口 |
| [Cactus](https://github.com/cactus-compute/engine) | 文本 | 预编译二进制覆盖 macOS，Linux 的 x86-64、ARM64、ARMv7、RISC-V 与 MIPS32el，Windows 的 x64 与 ARM64，Android 的 ARM64、ARMv7 与 RISC-V，以及 iOS、tvOS、watchOS、浏览器和 WASI Preview 2 | CPU 与 Metal | MIT（引擎源码）；Python 绑定仓库 Apache 2.0 | C++ 引擎，以原生程序、静态库、Python wheel 和 Wasm 形态发布 |
| [tract](https://github.com/sonos/tract) | 张量 | Linux、macOS、Windows，嵌入式 ARM 设备和浏览器 WebAssembly | ARM CPU、NVIDIA 与 Apple GPU | MIT 或 Apache 2.0 | Rust 写的推理引擎，Sonos 用它做唤醒词和流式语音识别 |
| [Paddle-Lite](https://github.com/PaddlePaddle/Paddle-Lite) | 张量 | Android、iOS、嵌入式 Linux、Windows、macOS 和 Linux 主机 | CPU 覆盖 ARM 和 x86；GPU 为 OpenCL 和 Metal；NPU 经统一适配层 NNAdapter 接入华为麒麟、昇腾、昆仑芯、高通 QNN、寒武纪、芯原 TIM-VX、Android NNAPI、联发科、颖脉和亿智，另有 Intel OpenVINO | Apache 2.0 | 提供 C++、Java 和 Python 接口；只负责执行的内核部分可以单独部署 |

### 覆盖面较窄的引擎

只面向特定系统或特定设备：

| 引擎 | 数据形态 | 操作系统 | 硬件后端 | 许可证 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Ollama](https://github.com/ollama/ollama) | 文本 | macOS、Windows、Linux，另有 Docker 镜像 | README 列出的后端是 llama.cpp，FAQ 提到 Apple 平台上的 MLX | MIT | 带 REST API 和模型库的服务层 |
| [MNN](https://github.com/alibaba/MNN) | 张量 | iOS 8.0 及以上、Android 4.3 及以上、带 POSIX 接口的嵌入式设备 | CPU 覆盖 x86、ARM 和 RISC-V；GPU 为 OpenCL、Vulkan、Metal 和 CUDA；NPU 有 Core ML、Hexagon、NeuroPilot、HIAI、NNAPI 和 QNN | Apache 2.0 | 无依赖；Android 核心库约 800KB，iOS 上链接后应用增大约 2MB；支持在设备上训练 |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | 张量 | Windows 10 与 11、Linux（Ubuntu、RHEL、openSUSE）、macOS（Apple 芯片） | CPU 可运行在 Intel 和 ARM 处理器上，GPU 和 NPU 只支持 Intel 自家 | Apache 2.0 | 提供 C++、Python、C 和 Node.js 接口；GenAI 库负责语言模型的推理流水线 |
| [MindSpore Lite](https://www.mindspore.cn/lite) | 张量 | iOS、Android、LiteOS，并作为 HarmonyOS NEXT 的内置 AI 引擎 | CPU、GPU、NPU 异构调度 | Apache 2.0 | 华为的轻量化推理引擎，文档中还有端侧训练和 MCU 上的推理 |
| [TFLite Micro](https://github.com/tensorflow/tflite-micro) | 张量 | 裸机、DSP 和微控制器 | Arm Cortex-M（CMSIS-NN）、Cadence Xtensa、Qualcomm Hexagon 和 x86 | Apache 2.0 | 面向几十到几百 KB 内存的设备；Arduino、ESP32、Renesas 等有社区移植 |
| [ESP-DL](https://github.com/espressif/esp-dl) | 张量 | 乐鑫 ESP 系列芯片 | ESP 芯片的 CPU | MIT | 面向 AIoT 的轻量推理框架，自带量化工具 ESP-PPQ |

### 绑定单一厂商芯片的引擎

共同模式是在 PC 上用厂商工具把模型准备好，再到设备上用厂商运行时推理：

| 引擎 | 数据形态 | 厂商 | 目标硬件与后端 | 许可证 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Core ML](https://developer.apple.com/documentation/coreml) | 张量 | Apple | macOS、iOS、iPadOS、Mac Catalyst、tvOS、watchOS 和 visionOS；CPU、GPU 与 Neural Engine | 系统框架，随操作系统提供 | 可在设备上训练与微调；转换工具 [coremltools](https://github.com/apple/coremltools) 为 BSD 许可 |
| [Windows ML](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/overview) | 张量 | 微软 | Windows；经执行提供者使用 CPU、GPU（DirectML）和 NPU，执行提供者由 Windows 负责安装和更新 | 系统组件，基于 ONNX Runtime | NPU 与特定 GPU 的执行提供者要求 Windows 11 24H2 及以上；[DirectML](https://github.com/microsoft/DirectML) 已进入维护模式，仓库 README 建议改用 Windows ML |
| [TensorRT](https://github.com/NVIDIA/TensorRT) 与 [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | TensorRT 为张量，TensorRT-LLM 为文本 | NVIDIA | NVIDIA GPU；TensorRT 的构建示例还包括 Jetson 和 DriveOS（Linux、QNX） | TensorRT 的开源组件为 Apache 2.0；TensorRT-LLM 为 Apache 2.0，部分预编译内核受 NVIDIA 软件许可约束 | TensorRT 是通用推理 SDK；TensorRT-LLM 面向语言模型，构建的是 TensorRT engine |
| [QNN](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html) | 张量 | Qualcomm | 骁龙平台的 CPU、GPU 和 HTP（NPU） | Qualcomm 专有 SDK；ONNX Runtime 的 QNN 插件仓库为 MIT | HTP 后端只接受量化模型；插件仓库由 Qualcomm 维护 |
| [RKNN](https://github.com/airockchip/rknn-toolkit2) 与 [RKLLM](https://github.com/airockchip/rknn-llm) | RKNN 为张量，RKLLM 为文本 | 瑞芯微 | RK3588、RK3576、RK3566 与 RK3568、RK3562、RV1103 与 RV1106、RV1103B 与 RV1106B、RV1126B 和 RK2118 的 NPU；RKLLM 只支持 RK3588、RK3576、RK3562 和 RV1126B | RKNN SDK License，自有协议 | NPU 驱动随 Rockchip 内核开源；运行时提供 C 和 C++ 接口 |
| [CANN](https://www.hiascend.com/cann) | 张量 | 华为 | 昇腾 NPU | 未核查 | ONNX Runtime 和 llama.cpp 都有 CANN 后端 |
| [Vitis AI](https://github.com/Xilinx/Vitis-AI) | 张量 | AMD | AMD 自适应 SoC 与 Alveo 卡，以及 Ryzen AI 的 NPU | 仓库为 Apache 2.0 | ONNX Runtime 的 Vitis AI 执行提供者在会话启动时为目标加速器编译模型 |
| [Ethos-U](https://docs.pytorch.org/executorch/main/backends/arm-ethos-u/arm-ethos-u-overview.html) | 张量 | Arm | Ethos-U55、U65 和 U85 NPU，面向边缘与 IoT 场景 | 未核查 | 用 Vela 编译器按加速器配置编译模型；ExecuTorch 有对应后端 |
| [TPU-MLIR](https://github.com/sophgo/tpu-mlir) | 张量 | 算能 | 算能 TPU | BSD 2-Clause，第三方组件除外 | 开源编译器，输入 PyTorch、ONNX、TFLite 和 Caffe 模型 |
| [HailoRT](https://github.com/hailo-ai/hailort) | 张量 | Hailo | Hailo-10 和 Hailo-15，Hailo-8 系列在另一个分支 | libhailort 为 MIT，GStreamer 插件为 LGPL 2.1 及以上 | 运行在主机处理器上的运行库，提供 C 和 C++ 接口和驱动 |

补充说明：另外几个引擎已不再演进，没有列入上表。[Arm NN](https://github.com/ARM-software/armnn) 的 README 写明它是 legacy 项目，不再由 Arm 积极维护；Google 的 [Edge TPU 旧仓库](https://github.com/google-coral/edgetpu) 自述代码已不再维护；瑞芯微的 rknpu2 仓库并入了 rknn-toolkit2。腾讯的 [TNN](https://github.com/Tencent/TNN) 与小米的 [MACE](https://github.com/XiaoMi/mace) 都没有归档，但仓库分别自 2025 年 5 月和 2024 年 6 月起没有新推送。仍在上表里的引擎中，Paddle-Lite 仓库最近一次推送在 2026 年 4 月。

## 2. 按模型文件格式划分

各引擎只认一种或几种模型文件格式。按支持的范围分三组，一类能直接加载通用格式，一类只认自家格式但转换工具公开，一类只认生态或厂商内部格式。

### 直接加载通用格式的引擎

ONNX 是行业通用的交换格式，由 PyTorch、TensorFlow 等框架或 scikit-learn 等库导出，多家引擎都能直接加载：

| 引擎 | 直接加载的格式 | 备注 |
| --- | --- | --- |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | ONNX | 官方称也可用于 PyTorch、TensorFlow/Keras、TFLite、scikit-learn 等来源的模型 |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | ONNX、TensorFlow Lite、PaddlePaddle、TensorFlow、PyTorch 和 JAX/Flax | 转成自己的中间表示后执行，不依赖原框架 |
| [TensorRT](https://github.com/NVIDIA/TensorRT) | ONNX | 导入路径另有 Torch-TensorRT、Hugging Face 的 Optimum 和 Network Definition API |
| [Windows ML](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/overview) | ONNX | 基于 ONNX Runtime |
| [tract](https://github.com/sonos/tract) | ONNX 和 NNEF | 先把模型优化成自己的中间格式，再配一个小运行时执行 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | ONNX | 格式通用，但只用于语音模型 |

### 只认自家格式、转换工具公开的引擎

这类引擎不直接读通用格式，要先用公开的工具把模型转成自家格式：

| 引擎 | 支持的格式 | 模型文件从哪里来 |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF | 仓库里的转换脚本从 safetensors 等权重生成；Hugging Face 上有在线转换的 GGUF-my-repo 空间 |
| [Ollama](https://github.com/ollama/ollama) | GGUF，或 safetensors 权重目录 | Modelfile 的 FROM 指向文件或目录后执行 ollama create；导入 GGUF 时不做量化 |
| [LiteRT](https://github.com/google-ai-edge/LiteRT) 与 [TFLite Micro](https://github.com/tensorflow/tflite-micro) | .tflite | 模型经 LiteRT 或 TensorFlow 转换；PyTorch 模型经 [LiteRT Torch](https://github.com/google-ai-edge/litert-torch) 转换，它基于 torch.export |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | .litertlm | 用 LiteRT Torch 的生成式接口重新组织语言模型后导出 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | .tflite，或 .task 模型包 | 单个模型的任务直接加载 .tflite；由多个模型组成的任务把它们打成一个模型包 |
| [NCNN](https://github.com/Tencent/ncnn) | param 与 bin | pnnx 从 PyTorch 和 ONNX 模型转换；旧版的 Caffe、MXNet 和 Darknet 有兼容转换器 |
| [ExecuTorch](https://github.com/pytorch/executorch) | .pte，权重可以分出为 .ptd | torch.export 导出后按目标后端编译 |
| [MNN](https://github.com/alibaba/MNN) | MNN 格式 | MNN-Converter 从 TensorFlow、Caffe、ONNX 和 TorchScript 转换 |
| [Paddle-Lite](https://github.com/PaddlePaddle/Paddle-Lite) | Paddle 推理模型，再用 opt 工具优化 | 模型由 PaddlePaddle 保存，或由开源的 X2Paddle 从 Caffe、TensorFlow、ONNX 和 PyTorch 转换 |
| [MindSpore Lite](https://www.mindspore.cn/lite) | ms 模型 | converter_lite 工具接收 MindSpore、TensorFlow Lite、Caffe、TensorFlow、ONNX 和 PyTorch 模型 |
| Core ML | .mlpackage | coremltools 从 TensorFlow、PyTorch 和 scikit-learn、XGBoost、LibSVM 转换 |
| [Cactus](https://github.com/cactus-compute/cactus) | .cact | cactus convert 接收 PyTorch 模型，经 torch.export 转换；官方标注为实验性 |
| [ESP-DL](https://github.com/espressif/esp-dl) | .espdl | 自带的 ESP-PPQ 从 ONNX、PyTorch 和 TensorFlow 模型量化导出 |

### 只认生态或厂商内部格式的引擎

这类格式的文件只为一个生态或一家芯片服务：

| 引擎 | 支持的格式 | 模型文件从哪里来 |
| --- | --- | --- |
| [RKNN](https://github.com/airockchip/rknn-toolkit2) | .rknn | RKNN-Toolkit2 在 PC 上转换，官方示例从 ONNX 模型转换 |
| [RKLLM](https://github.com/airockchip/rknn-llm) | .rkllm | RKLLM-Toolkit 在 PC 上转换与量化，安装包随仓库提供 |
| [TPU-MLIR](https://github.com/sophgo/tpu-mlir) | bmodel | 开源编译器，输入 PyTorch、ONNX、TFLite 和 Caffe 模型 |

转换产物换一块芯片还能不能用，取决于格式。ONNX、.tflite 和 param 这类文件不针对具体芯片。编译类格式则绑定目标。RKNN 的转换脚本要写明 target_platform；ExecuTorch 的 .pte 按目标后端做了专门化，官方说明为一种硬件委派的 .pte 不是通用模型文件；Arm Ethos-U 的模型要用 Vela 编译器按加速器配置编译。用这类格式时，每种目标芯片要各备一份文件。

## 3. 按模型架构划分

格式对上之后，还要看引擎是否支持这个模型的架构。通用引擎按算子执行，架构不受限，但受算子覆盖约束；其余引擎只支持特定架构。下面只列已核实的支持范围。

### 实现通用算子面的引擎

视觉、语音、文本都能执行：

| 引擎 | 算子覆盖的边界 | 备注 |
| --- | --- | --- |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 每个 ONNX Runtime 版本支持到某一版 ONNX 算子集，1.20 对应第 21 版；各执行提供者只接得住其中一部分算子 | 官方称所有版本都能运行第 7 版及以上的 ONNX 算子集 |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | 导入时转成自己的中间表示 | GenAI 库提供语言模型的推理流水线 |
| [LiteRT](https://github.com/google-ai-edge/LiteRT) | .tflite 文件的算子表引用一组内置算子 | 配套 LiteRT-LM 和量化工具 AI-Edge Quantizer |
| [MNN](https://github.com/alibaba/MNN) | 转换器支持 158 个 ONNX 算子、178 个 TensorFlow 算子和 163 个 TorchScript 算子 | MNN-LLM 和 MNN-Diffusion 建在引擎之上 |
| [NCNN](https://github.com/Tencent/ncnn) | 取决于 pnnx 对 PyTorch 和 ONNX 算子的支持 | README 自述在传统与移动端 CNN 上仍然很强，目前的使用已超出只部署 CNN 的范围 |
| [ExecuTorch](https://github.com/pytorch/executorch) | 取决于 torch.export 能否捕获，以及算子、运行时和所选后端的覆盖；后端不支持的子图用 CPU 上的通用实现 | 自带语言、语音、多模态和视觉示例 |
| [Paddle-Lite](https://github.com/PaddlePaddle/Paddle-Lite) | opt 工具能列出模型中的算子并判断各硬件平台下的支持情况 | 模型先经 opt 工具优化再运行 |
| [MindSpore Lite](https://www.mindspore.cn/lite) | 文档列有 Lite 算子和 Codegen 算子的支持清单 | HarmonyOS NEXT 的内置 AI 引擎 |
| [Cactus](https://github.com/cactus-compute/cactus) | cactus convert 把 PyTorch 计算图转成运行时图；模型家族相关的知识放在任务适配器里，已列出的适配器有 6 类 | 转换整体标注为实验性 |
| [tract](https://github.com/sonos/tract) | 按 ONNX 和 NNEF 文件记录的计算图执行 | Rust 实现 |

### 只支持特定架构的引擎

| 引擎 | 支持范围 | 备注 |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [Ollama](https://github.com/ollama/ollama) | 语言模型；视觉语言模型有 Gemma 3 与 4、Qwen2-VL、Qwen2.5-VL、InternVL 2.5 与 3、SmolVLM2 和 Pixtral；音频输入有 Voxtral、Qwen3-ASR 和 Ultravox；语音合成有 Qwen3-TTS 和 Kokoro | 架构清单写在源码 llama-arch.cpp 的一张表里，2026 年 12 月读取时有一百八十多项，多模态的投影类型另有 99 项；清单外的模型在加载时报 unknown model architecture |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | 只有 OpenAI 的 Whisper 语音识别模型 | 整个模型的实现都在 whisper.h 和 whisper.cpp 两个文件里，其余部分是 ggml 库 |
| [MLC-LLM](https://github.com/mlc-ai/mlc-llm) | 语言模型 | 编译式，自带 OpenAI 兼容接口 |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | Gemma、Llama、Phi-4、Qwen 等语言模型 | 支持视觉与音频输入、工具调用 |
| [RKLLM](https://github.com/airockchip/rknn-llm) | 官方清单有 20 项，含 LLAMA、Qwen、Gemma、DeepSeek-R1 蒸馏版、Qwen2-VL 与 Qwen3-VL、MiniCPM-V | 只能运行在瑞芯微的支持芯片上 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Zipformer、Paraformer、CTC 和 Whisper 等语音模型 | 文件是通用的 ONNX，能跑哪些模型由清单决定 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | 每个任务有固定的模型接口，例如姿态任务由一个人体检测模型和一个关键点模型组成 | 任务在 CPU 或 GPU 上执行 |

两类引擎的范围都在变。llama.cpp 的定位是 LLM 与 MLLM 推理，支持图像、音频和视频输入，也能做语音合成；通用引擎则在补语言模型这一块，LiteRT 有 LiteRT-LM，OpenVINO 有 GenAI，MNN 有 MNN-LLM。瑞芯微把 NPU 上的语言模型单独做成了 RKLLM，与视觉模型的 RKNN 分开。

## 补充资料

这里补充正文没有链接到的网站。

- [OpenVINO 系统要求](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html)：CPU、GPU 与 NPU 各自支持的硬件和操作系统
- [Paddle Lite 预编译库下载](https://www.paddlepaddle.org.cn/lite/develop/quick_start/release_lib.html)：含 Windows 在内的预编译库
- [Qualcomm 神经网络架构文档](https://docs.qualcomm.com/bundle/publicresource/topics/overview/QNN.html)：QNN 与 SNPE 说明
