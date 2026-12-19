# 边缘 AI 生态

本文围绕在设备上运行 AI 模型展开，分三部分。第一部分讲把一个模型运行起来所需的通用基础知识，覆盖推理的计算本质、模型文件的格式与获取、硬件、引擎与框架；第二部分盘点端侧的现状，覆盖端侧特有的模型、硬件支持、执行引擎与系统集成；第三部分梳理与 Wasm 相关的生态。按任务分类的模型清单和按维度分类的引擎清单分别成册，见 [端侧小模型分类清单](edge-small-model-catalog.md) 与 [端侧执行引擎分类清单](edge-engine-catalog.md)。文中信息截至 2026 年 12 月。

## 目录

- [第一部分 运行 AI 模型的基础知识](#第一部分-运行-ai-模型的基础知识)
  - [第 1 章 模型与推理的计算本质](#第-1-章-模型与推理的计算本质)
  - [第 2 章 模型文件](#第-2-章-模型文件)
  - [第 3 章 硬件基础](#第-3-章-硬件基础)
  - [第 4 章 执行推理的引擎](#第-4-章-执行推理的引擎)
  - [第 5 章 训练与导出模型的框架](#第-5-章-训练与导出模型的框架)
- [第二部分 端侧 AI 的生态现状](#第二部分-端侧-ai-的生态现状)
  - [第 6 章 端侧的小型模型](#第-6-章-端侧的小型模型)
  - [第 7 章 端侧的硬件支持](#第-7-章-端侧的硬件支持)
  - [第 8 章 端侧的执行引擎](#第-8-章-端侧的执行引擎)
  - [第 9 章 llama.cpp 的端侧适配与运行](#第-9-章-llamacpp-的端侧适配与运行)
  - [第 10 章 端侧的落地与部署](#第-10-章-端侧的落地与部署)
- [第三部分 Wasm 相关的 AI 生态](#第三部分-wasm-相关的-ai-生态)
  - [第 11 章 Wasm 的运行机制与生态现状](#第-11-章-wasm-的运行机制与生态现状)
  - [第 12 章 引擎运行在 wasm 之外](#第-12-章-引擎运行在-wasm-之外)
  - [第 13 章 引擎运行在 wasm 之内](#第-13-章-引擎运行在-wasm-之内)
  - [第 14 章 Wasm 的硬件加速接入](#第-14-章-wasm-的硬件加速接入)

## 第一部分 运行 AI 模型的基础知识

本部分讲把一个模型运行起来所需的通用知识，不区分服务器还是设备。先看推理在计算上是什么、模型以什么文件存在、从哪里获取，再看执行推理的硬件、引擎与框架。

### 第 1 章 模型与推理的计算本质

把模型与推理拆开看，主体是一大批数字，过程是一套按网络结构组织、以乘法和加法为主的运算。把输入沿着网络算到输出是前向传播，每层运算所用的数字是权重，固定形态的运算封装成算子，组网的方案是模型架构，架构落到执行上就是计算图。

#### 1.1 前向传播

神经网络是一类由大量简单运算分层组织起来的计算结构，数据从第一层进入，每层对传入的数据做一轮以乘法和加法为主的运算，把结果交给下一层，最后从末层得到输出，常见模型从几层到上百层不等。每层算出的中间结果叫激活值。把输入沿着层一路算到输出，这个过程称为前向传播，也叫前向计算。

对话类模型生成文本是逐 token 进行的。token 是文本按词表切成的片段，一个词、一个字或词的一小段都算，负责切分与拼回文本的工具叫分词器。上一次输出的 token 拼进输入，模型执行一次前向传播产出下一个 token，循环到生成结束，[Baseten 的推理指南](https://www.baseten.co/blog/llm-transformer-inference-guide)把这一阶段称为自回归生成（autoregressive generation）。生成过程因此由成百上千次前向传播组成，每次都要流过整个模型，这一结构决定了生成类任务的耗时与内存特性。

前向传播每一步的直接产出并不是现成的文字，而是词表上的一份概率分布。模型给每个候选 token 各打一个分，换算成加起来等于一的一组概率，下一个 token 就从这里挑。挑取的规则叫解码策略，常见的几种如下：

- **贪心解码**：永远取概率最大的候选，输出完全固定，同一个问题每次得到同样的回答；
- **带温度的随机采样**：按概率随机抽取，温度参数控制随机性的强弱，温度越低越接近贪心，越高越发散；同一个问题每次回答不一样，原因就在带随机性的抽取上；
- **top-k 与 top-p 截断**：先把候选截到概率最高的 k 个（top-k）或累计概率达到 p 的一小段（top-p），再在剩下的候选里随机抽取，免得抽到概率很低、不合常理的词。

llama.cpp 这类引擎的采样参数 temperature、top_k、top_p，对应的就是这些开关。

生成式任务还有一笔随长度增长的内存开销。生成时每一步的计算都要把新 token 与之前所有 token 配对，配对用到每个历史 token 的两个向量，Key 与 Value。它们本是各层算出的激活值，算过一次就不再变化，每步重算纯属浪费，引擎把它们缓存下来反复使用，这份缓存就是 KV cache，[vLLM 的博客](https://vllm.ai/blog/2023-06-20-vllm)给过一句直接的定义，自回归解码中所有输入 token 产生的 attention key 与 value 张量被保存下来用于生成后续 token，说的就是它。它随上下文长度线性增长，越聊越长、读的文档越长，这块缓存越大，生成式任务的内存特性由它决定。

#### 1.2 权重

前向传播中每层运算所用的数字就是权重。一个模型的主体就是它的全部权重，小到几百万个、大到几十亿个，模型学到的全部知识都记录在这些数字里。

权重的数值不是人工设定的，而是训练得来的。训练阶段程序拿大量输入与对应正确答案的数据反复执行前向传播，把输出与正确答案比对得出误差，再按误差微调权重，循环到效果足够好为止；推理阶段权重固定下来不再变化，程序只执行前向传播给出结果。推理与训练共用同一套网络结构与前向计算，差别只在权重是否继续更新。

#### 1.3 算子

任何神经网络，不管多复杂，最后都归结为矩阵相乘、卷积、激活函数、张量拼接这样一串基础运算，算子就是这些基本运算的封装。一类固定形态的运算对应一个算子，可以把它当成函数库里的一个函数，输入一个或几个张量，输出一个张量。张量是对多维数组的统称，一维的列表、二维的表格以及更高维的数组都算。常见的算子如下：

- **矩阵乘**：矩阵是排成行列的数字表格，矩阵相乘按固定规则对两张表批量做乘法和加法，得到一张新表，是神经网络最主要的运算
- **卷积**：用一个很小的数字窗口在图像上一格一格滑动，每个位置做一次乘加，图像模型靠它抓取边缘这类局部特征
- **ReLU 激活**：把输入中的负数归零，正数原样保留
- **张量相加**：两个形状相同的张量逐个位置相加
- **张量拼接**：按维度把两个张量拼成一个

#### 1.4 模型架构与计算图

模型架构就是把算子组织成网络的方案，说明用哪些算子、怎么组合、重复多少层、每层多宽、层间怎么连接。算子与架构是通用件与设计的关系，常用算子就几十种、全行业共用，架构是各家各自的设计，设计新架构并不发明新算子，只是新的组织方式。同一架构配上不同权重、取不同的层数与层宽，就是同一家族的不同尺寸。

模型处理的数据类型叫模态，文本、图像、语音、视频各算一种。架构的设计要迁就模态，不同模态的数据形态不同，适合的网络组织方式也不同：

- **文本**：字词排成有先后顺序的序列，适合逐 token 处理、每一步都能参考前文的结构，Transformer 是代表；
- **图像**：像素排成二维网格，相邻的像素关系紧密，适合小窗口滑动的卷积；后来的 ViT 把图切成小块当作序列处理，等于把文本的架构思路搬到图像上；
- **语音**：采样点按时间排成序列，介于文本与图像之间，前面两类思路都有人用。

模态与架构的对应不是一对一，同一种模态有多种架构可选，同一个架构家族也能跨模态使用，Transformer 从文本起家，图像与语音后来都用上了。多模态模型是把几种模态接进同一个网络的产物，常见做法是给每种模态配一个编码器，由它把这路数据转成向量再汇进主干，视觉语言模型就是视觉编码器加语言模型的组合。

计算图是架构落到执行上的具体形态，回答算子按什么顺序调用的问题。把模型从输入到输出的整个计算过程组织成一张流程图，每个节点是一个算子，节点之间的边表示数据的流动方向，一次前向传播就是从入口出发沿边逐个节点执行，每个节点做完运算把输出交给下游节点。执行程序照图调用算子即可，不必理解模型在算什么。

### 第 2 章 模型文件

模型以文件的形式保存、拷贝与加载，文件的主体是权重，分词器、配置这些配套件或打进同一个文件、或随它一起发布。同一个模型可以以好几种文件格式存在，格式决定了用哪个引擎加载、要不要自己转换；文件与内存占用的大小由量化决定；从哪里下载、受什么许可约束，则是渠道与许可两道环节的事。

#### 2.1 模型文件的常见格式

常见的模型文件格式与主要使用者如下，传统机器学习的产物在表后单独说明：

| 格式 | 典型文件 | 主要使用者 | 特点 |
| --- | --- | --- | --- |
| [safetensors](https://github.com/huggingface/safetensors) | .safetensors | Hugging Face 上的文本、语音、视觉模型 | 只存张量数据，官方定位是安全（相对 pickle）且零拷贝，已成为 Hugging Face 上模型权重的通用存储格式；分词器和配置文件要随仓库一并下载 |
| [GGUF](https://huggingface.co/docs/hub/gguf) | .gguf | llama.cpp 生态与社区转换仓库 | 单文件打包权重、分词器和配置；档位名中的数字大致是每个权重的平均位数 |
| [ONNX](https://onnx.ai) | .onnx | ONNX Runtime；也是 scikit-learn 等传统模型的交换格式 | 用一份文件同时描述计算结构和权重 |
| [LiteRT](https://huggingface.co/litert-community) | .tflite；MediaPipe 把多个模型打成的 .task 模型包 | 安卓与 MediaPipe 工具链 | 官方组织按芯片型号发布不同的文件 |
| .cact | .cact | Cactus 引擎 | 专有格式，官方在 [Cactus-Compute](https://huggingface.co/Cactus-Compute) 组织发布，66 个仓库、约 20 个模型家族，同一模型的不同尺寸与量化档分仓存放 |
| PyTorch 检查点 | .bin、.pt | 训练与格式转换工具 | 本质是 [pickle](https://docs.python.org/3/library/pickle.html)，加载会执行文件内嵌的代码 |

传统机器学习的产物通常以 pickle 等序列化文件或转换后的 ONNX 发布，压缩用 ONNX 的 8 位量化或直接生成源码；另有 [JPMML](https://github.com/jpmml/jpmml-sklearn) 系列把 scikit-learn 流水线转成 PMML 格式，主要在 JVM 生态使用。

#### 2.2 模型文件的内容

模型文件里最基本、占体积最大的内容是权重，即各种形状的数值数组，以紧凑排列的字节块存放，这一点各格式都一样；其余是让权重能被正确组织与使用的说明信息，通常只有几千字节到几兆字节。除权重外，常见的记录内容有三类：

- **网络信息**：说明权重怎么组织成网络，计算图、架构名、层数与维度这类超参都算，各格式在这一项上差别最大；
- **分词器**：文本模型的词表与切分规则，GGUF 把它打进同一个文件，safetensors 这类格式放在随仓发布的独立文件里；
- **元数据**：格式版本、生成工具这类说明性杂项。

各格式的差别不在权重，在记多少网络信息、用什么结构去记，下表按官方规格整理：

| 格式 | 文件里记了什么 | 记录方式 | 执行方要自己准备什么 |
| --- | --- | --- | --- |
| ONNX | 完整的计算图，每个节点写明用哪个算子、输入输出接哪些张量 | 用 protobuf 装成一份结构化消息，计算图与权重都在消息里 | ONNX 算子的实现 |
| .tflite | 算子表、张量、权重缓冲与子图，子图记录算子与张量的连接 | 用 FlatBuffers 序列化 | TFLite 算子的实现 |
| ncnn 的 param 与 bin | param 逐层记录层类型与输入输出，bin 存权重 | 文本 param 与二进制 bin 两个文件配合 | 每种层的实现 |
| GGUF | 架构名、元数据与张量，没有节点记录 | 文件头加键值元数据表，再跟张量信息目录与对齐的数据块 | 该架构的网络代码 |
| safetensors | 张量的数据类型、形状与偏移，连架构名都没有 | 一段 JSON 头登记张量名与字节偏移，后接连续的数据块 | 全部网络代码 |

在 ONNX 与 .tflite 这类带图的格式里，算子只记一个名字，如 MatMul、Conv、Relu，名字指向格式规范定义的内置算子，运算过程本身不在文件里；张量以原始字节加形状的形式存放，整份文件就是一张节点清单加一组张量数据。文件里记得越少，执行的一方要自己掌握的组网知识就越多，上表右列的差别由此而来。

#### 2.3 量化

量化是压缩模型体积的主要手段，把 16 位浮点的权重换成更少的位数存储，推理时再近似还原。位数越少，文件与内存占用越小，近似还原引入的误差越大，量化就是在体积与精度之间取平衡。体积可以粗估，4-bit 量化约合每参数 0.6 字节，1B 参数对应 600–700 MB 文件。

GGUF 生态把量化档位做成了发布内容的一部分。社区转换仓库的 [Qwen3-0.6B](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF) 带有 24 个档位文件，bf16 要 1.51 GB，多数用例的默认档 Q4_K_M 只要 0.48 GB、约为 bf16 的三分之一；Q8_0 接近原始精度，2 位档质量明显下降。同一个模型端侧装不装得下，主要就看选哪一档。

官方也开始自己发量化版，Qwen 官方发布 GGUF 的仓库有 [54 个](https://huggingface.co/Qwen/models?search=GGUF)，谷歌在 [LiteRT 官方组织](https://huggingface.co/litert-community)发布 Gemma 系列，官方没覆盖的档位由社区转换仓库补齐。GGUF 之外的格式量化各有做法，[ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) 提供动态与静态两种 8 位量化，LiteRT 的[官方量化文档](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization)给出 float16、动态范围与全整型三档。

#### 2.4 下载渠道与许可证

模型从作者到使用方，中间隔着渠道与许可两道环节。渠道决定从哪里下载、要不要登记审批；许可由作者随模型文件发布，决定能不能商用、能不能再提供给第三方、提供时要附带什么条件。许可跟着文件走，与渠道无关。同一模型家族的不同档位许可可能不同，代码与权重也可能各持一套，判断要落到文件粒度，家族级的整体结论靠不住。

本文调研的模型几乎全部以 [Hugging Face](https://huggingface.co) 为首发渠道，它是美国公司运营的模型托管平台，基本机制如下：

- **仓库与模型卡**：每个模型一个仓库，模型文件与一份 README 放在里面，README 在首页展示出来就是模型卡，写明模型是什么、怎么用、什么许可证，[Qwen3-0.6B 的模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)是一例；
- **config.json**：每个仓的 [config.json](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) 以 architectures 字段记录架构名（如 Qwen3ForCausalLM）；
- **接口与令牌**：网页之外可走接口，[api/models](https://huggingface.co/api/models/Qwen/Qwen3-0.6B) 返回仓库元数据的 JSON，模型文件经 resolve 地址下载，脚本化时用账号里创建的令牌做鉴权。

部分仓库是 gated，要求先登记再下载，分登记即放行（gated=auto）与人工审批（gated=manual）两级，接口返回的 JSON 里 gated 字段标着级别，[sap-rpt-1-oss 的接口页](https://huggingface.co/api/models/SAP/sap-rpt-1-oss)打开即见。能不能脚本化，取决于登记之后由谁放行：

- **auto 级**：页面上是同意条款即可访问的确认框。程序带账号令牌调用登记接口，等于替人在网页上点同意，提交即生效，登记与下载可无人值守地跑进流水线，例如 [SAP 的 sap-rpt-1-oss](https://huggingface.co/SAP/sap-rpt-1-oss)；
- **manual 级**：页面上是提交申请的表单。登记接口同样能提交，但要等仓库方真人批准，批准前下载一直被拒，平台要走人工申请并保留授权记录，例如 [Gemma 3](https://huggingface.co/google/gemma-3-4b-it)。

gated 仓库的文件受保护，但模型卡通常公开，读不到时可用 ModelScope 镜像。

Hugging Face 之外的渠道作为补充：

- [ModelScope 魔搭](https://modelscope.cn)：阿里巴巴运营的国内平台，热门模型多有镜像，gated 模型的模型卡在此通常可以读到；
- [魔乐社区](https://modelers.cn)：国内社区的模型托管平台，可作为补充来源；
- [HF-Mirror](https://hf-mirror.com)：公益项目，自述用于镜像 huggingface.co，帮助国内开发者稳定下载模型与数据集；
- [Ollama Library](https://ollama.com/library)：Ollama 打包好的模型库，以模型名直接拉取，按拉取次数计数；
- PyPI 等包管理器：库与工具走 pip 安装（如 safetensors、scikit-learn），传统机器学习工具同样如此。

部分网络环境访问不了 Hugging Face，这时可用上面的渠道获取模型。同一模型在不同渠道的版本可能不同步，收录时应以官方发布仓为准。

许可按条款分类型，常见类型与对使用的影响如下：

| 类型 | 典型代表 | 对使用的影响 |
| --- | --- | --- |
| 宽松许可 | Apache 2.0、MIT、BSD（[Qwen3-VL](https://huggingface.co/collections/Qwen/qwen3-vl)、[Chronos](https://huggingface.co/collections/amazon/chronos-models-and-datasets)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)） | 可商用，也可以随平台交给用户，保留版权与许可声明即可 |
| 附加署名条款 | [TabPFN v2](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)（Apache 2.0 加署名要求） | 仍是开源许可，随平台交给用户时要附带署名等额外条件 |
| 使用限制许可 | CreativeML OpenRAIL（[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)、PixArt-Σ） | 许可文本含专门的使用限制章节，对产出内容附加约束 |
| 非商业许可 | [Moirai](https://huggingface.co/Salesforce/moirai-2.0-R-small)（CC-BY-NC）、Depth Anything V2 非 small 档、EXAONE-Tabular 权重 | 仅限研究与个人用途，商用时需排除或另购授权 |
| 要求开源的许可 | [YOLO 系列](https://github.com/ultralytics/ultralytics)（AGPL-3.0 或企业许可） | 模型免费，商用要么履行开源义务、要么购买企业许可 |
| 自有社区许可 | [LFM 系列](https://www.liquid.ai/lfm-license)（年营收超 1000 万美元需商用授权）、NXAI 社区许可 | 条款逐家不同，年营收门槛这类条件要读原文 |
| 按档位分许可 | [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)、[Qwen2.5-VL](https://huggingface.co/collections/Qwen/qwen25-vl)、[FLUX.2](https://huggingface.co/collections/black-forest-labs/flux2) | 同一模型家族不同档位许可不同：small 档宽松、3B 档仅限研究、4B 档宽松而 9B 非商用；逐档确认 |
| 代码与权重分离 | [InsightFace](https://github.com/deepinsight/insightface)、EXAONE-Tabular | 代码宽松、预训练权重受限，取用时分开判断 |
| 训练数据条款传导 | [D-FINE](https://github.com/Peterande/D-FINE) 的 Objects365 预训练权重 | 权重可能继承训练数据集的条款 |

拿到文件后，许可的判断还有两处要看仔细。Hugging Face 的许可证标签分标准名与自定义名两类，标准名如 apache-2.0、mit，直接对应开源许可原文；自定义名如 [priorlabs-1-1](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)，条款没有标准化，要逐字读原文。许可也在收紧，2026 年的新版本里，[TimesFM](https://huggingface.co/collections/google/timesfm-release) 3.0、[TabFM](https://huggingface.co/google/tabfm-1.0.0-pytorch)、[TabPFN 3.5](https://huggingface.co/Prior-Labs) 等从宽松转为非商业，旗舰档位收紧正在成为常态。

这些判断落到平台的收录动作上。把模型交给用户时随包附带许可文本与版权声明，OpenRAIL 一类许可还要在使用说明中转述使用限制；默认白名单只收宽松许可的模型，非商业、要求开源与自有许可的模型逐个审阅后再决定。

### 第 3 章 硬件基础

模型跑起来之后快不快、装不装得下，取决于执行它的硬件。通用的 CPU 与 GPU 之外，还有 NPU、TPU 这类为神经网络定制的专用加速器，加上内存与带宽，共同构成推理的硬件基础，生成式模型另有一份 KV cache 带来的内存开销。

#### 3.1 CPU 向量指令与多核

CPU 是通用处理器，什么计算都能做，所有计算设备上都有，推理引擎因此都保留 CPU 路径，它也是各家引擎覆盖面最大的公约数。

CPU 加速推理的主要手段是向量指令。这类指令统称 SIMD（单指令多数据），一条指令同时操作多个数据。各家指令集都有自己的实现，x86 上是 SSE 与 AVX 系列，Arm 上是 Neon。[Arm 官方](https://www.arm.com/technologies/neon)对 Neon 的说明是，一条指令同时操作按 16×8 位、8×16 位、4×32 位等通道划分的多个数据，加速对象包括音视频处理、人脸识别、计算机视觉与深度学习。矩阵乘与卷积正是把同一类乘加运算铺开到大量数据上，天然适合向量化执行，深度学习在 CPU 上的加速基本围绕它展开。

CPU 的多核与频率同样影响推理表现。引擎把算子的执行分配到多个核心并行，长上下文的批量计算由此提速。

#### 3.2 GPU 并行结构与编程接口

GPU 由大量小核心组成，把同一运算铺开到成千上万份数据上并行执行，矩阵乘正合这种形态。训练与服务器推理以 GPU 为主力，端侧设备则看有没有 GPU、引擎接没接。

驱动 GPU 的编程接口分两层：

- **原生层**：程序直接调用操作系统与显卡厂商提供的接口。这些接口本为画图设计，后来都加了计算通道，矩阵运算这类通用计算同样能交给 GPU 执行。接口按厂商与平台分立，NVIDIA 的 GPU 走 [CUDA](https://developer.nvidia.com/cuda-toolkit)，配套编译器、运行时与加速库，只用于自家 GPU，定位覆盖嵌入式到数据中心；跨厂商的是 Vulkan，用在 Windows、Linux 与安卓；Apple 平台是 Metal。llama.cpp 按接口逐个实现后端，macOS 上 Metal 默认启用；
- **浏览器层**：WebGPU，给网页里的程序用。浏览器把 WebGPU 指令翻译成底层的 Vulkan、Metal 或 D3D12，程序不必按平台逐个适配，同一份代码在不同 GPU 上都能跑，[MDN 的 WebGPU 文档](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API)把它定位为提供通用 GPU 计算的接口。

GPU 用的工作内存叫显存，独立显卡与服务器 GPU 自带，容量通常比系统内存小。模型权重与 KV cache 都装进显存，计算才能全程在 GPU 上跑；装不下时可以把一部分层放到 GPU、其余留在 CPU，llama.cpp 的 -ngl 参数就是指定放多少层。

#### 3.3 NPU、TPU 专用加速与厂商绑定

NPU 是专门为神经网络运算设计的加速器，把矩阵乘这类主力运算做成专用电路，算 8 位、4 位的量化权重尤其快。它的算力以 TOPS 计量，这个单位就是每秒万亿次运算，13 TOPS 意味着每秒 13 万亿次，树莓派的 [AI HAT+](https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/ai-hat-plus.adoc) 加速模块即按 13 至 40 TOPS 标称。

用 NPU 的方式分两类：

- **系统级 AI 服务**：手机与 PC 特有的现成路径。操作系统预装模型并提供接口，应用调接口获取能力，系统服务把计算放到 NPU 上执行，Windows 的 Phi Silica（[硬件支持表](https://learn.microsoft.com/en-us/windows/ai/apis)）、苹果与安卓的系统模型服务都是这条，芯片各家的差异由系统替应用抹平，应用不必关心设备里装的哪家 NPU；
- **应用自带模型**：各场景通用的方式，从手机、PC 到瑞芯微板卡、昇腾服务器都是这么走。应用自带模型上 NPU，要经系统框架（苹果的 Core ML、安卓的 LiteRT）或芯片厂商的 SDK，llama.cpp 在骁龙平台的后端走的是这条路。

NPU 的生态是分散的，每家芯片配自家的软件栈。瑞芯微用 [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2) 在 PC 上把训练模型转换成 RKNN 格式，板上用 RKNN Runtime 执行，模型转出来就绑定芯片系列，换芯片要重转；华为昇腾配套 [CANN](https://www.hiascend.com/cann)；语言模型在瑞芯微上走 [RKLLM](https://github.com/airockchip/rknn-llm)，同一套做法。模型与程序在 NPU 之间不可移植，接入哪家 NPU 就要走进哪家的工具链，这是它与 CPU、GPU 生态的根本差别。

TPU 是 Google 的张量处理器，与 NPU 同属为神经网络运算定制的专用加速器。它的主场在数据中心，Google 训练自家大模型用的就是大批 TPU，外部使用者经 [Google Cloud 的 TPU 服务](https://cloud.google.com/tpu)租用这份算力。模型要上 TPU，同样得经 Google 自家的工具链编译，绑定的特征与 NPU 一样，只是对象只有 Google 一家。端侧曾有小型的 Edge TPU，做成 Coral 加速棒与开发板，只跑 8 位量化模型，配 LiteRT 生态。

#### 3.4 内存与带宽

推理对内存容量的需求来自两处：

- 权重在运行期间整体驻留内存，量化后的文件体积决定内存下限；
- 激活值与 KV cache 随输入尺寸与上下文长度增长。KV cache 按序列保存，一条序列就是一次完整请求，从输入的 token 一路记到生成结束；

两项合计有个经验速算，运行内存按模型文件体积的 2 倍预留，一份装权重本体，一份付激活值与 KV cache 这类运行开销。

内存的组织形式分两种：

- **独立显存**：服务器与工作站的独立 GPU 带自己的显存，上限就是这块显存的容量；
- **统一内存**：手机、轻薄本这类设备的 GPU 与 CPU 共用系统内存，Apple 在 [Metal 文档](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)里称之为统一内存模型，写明 Apple GPU 的 CPU 与 GPU 共享系统内存，上限就是设备的内存。

统一内存下，iOS 对单个应用的内存上限随设备而异，超出即被系统终止（[苹果内存文档](https://developer.apple.com/documentation/xcode/reducing-your-app-s-memory-use)）。

容量之外，生成速度还受内存带宽限制。带宽指每秒能从内存搬多少数据到运算单元，通常以 GB/s 计。权重加载后就常驻内存，但做乘加的电路在芯片另一头，每个数要参与计算，都得从内存搬进运算电路；芯片旁的缓存只有几十 MB，装不下几 GB 的权重，一层算完就被后面各层的数据挤出，到下一个 token 只能从头再搬。小批量下每个权重大致只被乘一次就换掉，算得快、搬得慢，瓶颈因此在带宽而不在算力。

要搬的字节数是固定的，约等于权重总量，即参数量乘以每参数字节数。Baseten 是一家模型推理云服务商，它的[推理指南](https://www.baseten.co/blog/llm-transformer-inference-guide)给出测算方法，小批量生成阶段单个 token 的时间约等于搬移的字节数除以内存带宽。以 4-bit 量化的 4B 模型为例，权重约 2.5 GB，带宽 10 GB/s 的设备单个 token 约 0.25 秒，折合每秒 4 个 token。

### 第 4 章 执行推理的引擎

执行推理靠引擎。应用调用引擎的加载与推理接口，由它把模型文件按结构逐层算出结果；引擎的运算实现依赖算子库，它针对具体芯片优化，被多个引擎共用。

#### 4.1 引擎的职责与接口

模型文件只是标注了计算结构的权重数据，自己不会计算。执行推理需要完成三类工作，按结构逐层调用矩阵乘、卷积这类基础运算，管理内存的分配与复用，把运算落到具体芯片的指令上。这些工作高度依赖硬件细节，对每个模型却都是同一套流程，于是从应用中独立出来，成为专门的推理引擎。应用只调用引擎的加载与推理接口，不必直接面对芯片；引擎也因此成为平台能力的边界，能加载哪些格式的模型、用上哪些硬件、跑在哪些操作系统，都由它决定。

应用程序经接口使用引擎，送进数据、取回结果。前向传播只接受特定形态的数值输入，真实世界的数据要先转换，推理的结果也要再转换回去，这两段工作分别叫预处理与后处理。视觉模型要把图片切块编码、把像素值归一化，输出候选框后要按置信度筛选并去掉重叠的框；语音模型要把音频切成帧，识别结果要拼成文本。这些转换要么由应用完成，要么由引擎承担，引擎承担到什么程度，体现在接口上流动的数据形态上，按抽象层级分三种：

- **张量数据**：纯粹的多维数值数组，一张图片是高、宽与颜色通道构成的三维数组，一段语音是采样点的序列，模型的权重与中间结果同样是各类维度的数组。ONNX Runtime、tract 这类引擎在张量层面工作，进出接口的都是数组，视觉模型的图片切块、语音模型的音频分帧，做的就是真实世界数据到张量的转换；
- **文本数据**：给人读写的字符串，llama.cpp 与 Cactus 这类语言模型引擎在文本层面工作，接口的进出就是文本，分词器、采样器与逐词生成的循环都在引擎内部完成；
- **任务级数据**：图片、音频帧这类真实世界数据直接进出接口，预处理、推理与后处理全部内置，接口返回的就是任务结果，MediaPipe 的视觉任务是这种形态。

三种形态的底层是同一套计算，各类引擎内部同样在做张量运算，差别只在数据到张量的转换由谁负责。转换由调用方完成的，接口进出的是张量；转换由引擎内置的，接口进出的是文本或任务级数据。

#### 4.2 支持的模型范围

引擎能不能跑某个模型，取决于三件事：

1. 文件格式：引擎能否把文件读进来；
2. 模型架构：读进来之后能否按模型的结构计算；
3. 配套工具：模型前后的处理是否齐备，不齐备的部分要由调用方自己实现。

其中模型架构这一项，关键在文件与引擎怎么分工，按网络结构放在哪一侧，引擎分成两类：

- **网络结构在文件里**（ONNX、.tflite 这类带计算图的格式）：文件自带完整的计算图，引擎只实现一套通用算子，执行时照着图逐节点调用，不挑任务类型；边界在算子覆盖，图里用到的算子引擎都得有实现，以 ONNX Runtime 为例，模型用的算子集版本高于引擎就跑不了，每个硬件后端接得住的又只是全集的一部分。
- **网络结构在引擎里**（GGUF、safetensors 这类不带图的格式）：文件只记一个架构名，组网由引擎实现，每种支持的架构各有一份计算逻辑，执行时按架构名查清单选用；边界在架构清单，清单外的模型即使转成这种格式也跑不了，清单可宽可窄，有的覆盖整类任务，有的只做几个模型家族。GGUF 规格把计算图列为将来的扩展，并写明计算图进了文件之后，执行器才不必自己实现架构。

一句话概括，一类认文件里的图，一类认自己实现的架构。

#### 4.3 算子库

引擎执行模型时要调用大量算子，这些算子的实现可以由引擎自研，也可以采用现成的算子库。算子库由专门团队维护、针对具体硬件深度优化，一个库可以同时服务多家引擎，免去了各家重复的优化工作。常见的算子库如下：

| 算子库 | 维护方 | 许可证 | 谁在用 |
| --- | --- | --- | --- |
| [ggml](https://github.com/ggml-org/ggml) | ggml-org | MIT | llama.cpp 和 whisper.cpp 的张量计算底座 |
| [XNNPACK](https://github.com/google/XNNPACK) | Google | BSD 3-Clause | README 自述为 TensorFlow Lite、TensorFlow.js 等框架提供底层算子；LiteRT 和 ExecuTorch 的 CPU 路径都走它 |
| [KleidiAI](https://github.com/ARM-software/kleidiai) | Arm | Apache 2.0 | 面向 Arm CPU 的微内核；llama.cpp 可以选用 |
| [CMSIS-NN](https://arm-software.github.io/CMSIS_6/latest/NN/index.html) | Arm | Apache 2.0 | 面向 Arm Cortex-M 的神经网络内核；TFLite Micro 和 ExecuTorch 的 Cortex-M 后端 |
| [oneDNN](https://github.com/uxlfoundation/oneDNN) | UXL Foundation | Apache 2.0 | README 自述被 PyTorch、TensorFlow、ONNX Runtime、OpenVINO、llama.cpp 等集成 |

#### 4.4 引擎的使用与集成

引擎的常见交付形态有四种，静态库、动态库、独立服务和命令行工具，其中库与服务是两种主要的集成方式。

作为库集成时，静态库与动态库都链接进应用，应用在进程内直接调用加载与推理接口，以库形态提供 C/C++ 接口是平台化集成的门槛。选库时要核对几件事：

- 目标平台：官方支持列表之外的设备能否从源码自行移植，取决于第三方依赖的多少；
- 体积与内存：库本身体积与运行时内存上限要装得进目标设备，有的引擎下探到微控制器级；
- 硬件后端：CPU 路径是否成熟，GPU 走 Vulkan、Metal 还是 CUDA，NPU 有没有现成后端；GPU 与 NPU 能力通常以后端插件（执行提供者、delegate、backend）接入，以 ONNX Runtime 为例，执行提供者按优先级排成一张列表，节点能被某个提供者执行就交给它，不能就落到 CPU，提供者既可以由引擎一方实现，也可以由芯片厂商以插件形式提供；
- 量化支持：吃不吃 8 位与 4 位权重、混合档位，是否配套量化工具；
- 许可证：宽松许可、LGPL 这类要求开源改动部分的许可与专有 SDK 的条款，决定引擎能否随平台一起交给用户、要附带哪些条件。

作为独立服务集成时，引擎以独立进程运行，应用经本机或网络接口调用，两者不必同语言、不必同进程，引擎可以独立升级。

命令行工具是最轻的使用方式，装好即用，适合先验证模型能否跑通。

无论哪种形态，社区活跃度都是选型的通用参考，更新节奏、模型生态配套与问题响应速度反映引擎的长期可用性。

### 第 5 章 训练与导出模型的框架

引擎运行的模型文件，多数是由框架训练并导出的。框架的能力覆盖模型生产的完整过程，搭建网络、训练权重、导出引擎认的格式都在框架内完成。框架一般只负责训练与导出环节，但它也能直接执行推理。

#### 5.1 常见主流框架

训练通常在多张 GPU 上长时间进行，依靠自动求导计算梯度、优化器更新权重、多卡之间分布式协同，这些能力都由框架提供。从零训练、微调、导出模型都在框架里完成；训好的模型投入运行时，通常不带框架本身，而是导出成模型文件，交给各家派生的执行引擎。常用的训练框架有这几个：

| 框架 | 维护方 | 许可证 | 定位 |
| --- | --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch) | [PyTorch 基金会](https://pytorch.org/foundation/) | BSD | 张量计算与基于自动求导的神经网络；端侧派生了 ExecuTorch |
| [TensorFlow](https://github.com/tensorflow/tensorflow) | Google | Apache 2.0 | 端到端的机器学习平台；端侧对应 LiteRT 路线 |
| [JAX](https://github.com/jax-ml/jax) | jax-ml | Apache 2.0 | 面向加速器的数组计算与程序变换库；README 自述是研究项目，不是 Google 的正式产品 |
| [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) | 百度 | Apache 2.0 | 工业级深度学习平台；端侧对应 Paddle-Lite |
| [MindSpore](https://github.com/mindspore-ai/mindspore) | 华为 | Apache 2.0 | 训练与推理一体的框架，可用于手机、边缘与云端；端侧对应 MindSpore Lite |

另有一批框架专门做了轻量化。它们依赖少、体积小，不追求全功能与完整生态，也不以训练集群为目标，训练与导出等一般在一台机器内完成；小而轻的形态让它们还能作为程序库编进应用程序。常见的轻量框架如下：

| 框架 | 维护方 | 许可证 | 定位 |
| --- | --- | --- | --- |
| [candle](https://github.com/huggingface/candle) | Hugging Face | MIT 或 Apache 2.0 | Rust 写的极简机器学习框架，注重性能与易用；官网的示例都直接在浏览器里运行 |
| [burn](https://github.com/tracel-ai/burn) | Tracel | MIT 或 Apache 2.0 | Rust 写的张量库与深度学习框架，训练与推理用同一份代码；后端覆盖 CUDA、ROCm、Metal、Vulkan、WebGPU 和纯 Rust 的 CPU 后端 |
| [tinygrad](https://github.com/tinygrad/tinygrad) | tiny corp | MIT | 自称介于 PyTorch 与 micrograd 之间的端到端深度学习栈 |
| [MLX](https://github.com/ml-explore/mlx) | Apple | MIT | Apple 芯片上的数组计算框架 |
| [TVM](https://github.com/apache/tvm) | Apache 软件基金会 | Apache 2.0 | 开源机器学习编译框架，把模型编译成可部署的最小模块 |

#### 5.2 框架的推理能力

引擎能跑模型，靠的是认得模型文件格式、按模型架构执行计算、带齐模型前后的处理这三样东西。这三样框架同样都有，所以框架可以直接用来做推理。两者的差别只有一处，就是模型的网络结构由谁来描述。

推理在计算上就是一次前向传播，而执行前向传播所需的算子是框架内置的，这本来就是训练的本职能力，框架的推理能力由此而来。使用时把网络结构写成一份源码，可以由框架附带，也可以由使用者自己写；权重照常从模型文件读入，框架按源码调用算子执行前向传播，推理就完成了。引擎那边网络结构有计算图与架构清单两条现成的路，框架这边的对应物就是这份源码。

框架用的文件也顺着这个逻辑。网络结构在源码里，文件只负责装权重，推理时读 safetensors 这样的纯权重格式；训练环节保存的检查点则是另一回事，如 [PyTorch 的 .pt](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)，里面除了权重还有优化器状态与训练进度，用途是中断后恢复训练，推理只需要其中的权重。

框架的推理能力与专门的推理引擎在使用上各有取舍。好处是不用把模型转换成引擎认的格式，纯权重文件直接读。代价有四条：

- 框架要同时支撑训练，自动求导、优化器这些设施跟着进了产物，推理用不上，但体积和依赖都背着，引擎则按部署需求裁剪；
- 引擎面向推理场景积累的能力，如模型前后的处理、量化格式、NPU 等厂商后端，框架大多没有；
- 发布形态上引擎更齐全，除静态库、动态库外还提供独立服务和命令行，安装即可使用，框架基本只以开发库的形式发布，要写出调用代码才能执行推理；
- 每支持一种新架构都要有人先把网络写成代码，引擎对清单之内或文件自带计算图的模型开箱即用。

#### 5.3 candle-yolo 示例

candle 官方的 [yolo-v8 示例](https://github.com/huggingface/candle/tree/main/candle-examples/examples/yolo-v8) 就是使用框架做推理的典型例子。candle 的 candle-transformers 组件附带了 125 个模型实现的文件与目录，其中没有 YOLOv8，网络代码由示例自己写成，没有使用任何推理引擎：

1. 网络结构写成代码。YOLOv8 的卷积块、C2f、SPPF、检测头各是一个结构体，每个结构体实现 forward 方法，方法体里只有卷积、激活、拼接这些框架提供的运算。这份代码的作用，等同于引擎里的架构清单；
2. 权重直接读 safetensors 文件。程序解析文件头，逐个张量读入并校验偏移和长度，不经过任何格式转换；
3. 训练与推理共用同一份网络代码。candle 的 VarBuilder 原本用于训练，负责提供各个层的权重。这里用 from_backend 把它接到第 2 步读出的张量集合上，网络代码一行不改：训练时它提供的是可训练的变量，推理时提供的是文件里读来的固定数值。推理本来就是关闭梯度计算后的前向传播，而前向传播是框架必须具备的能力；
4. 前后的处理由调用方完成。图片长边缩到 640 像素，边长向下取整到 32 的倍数，像素值归一化到 0 到 1；网络输出候选框后，按置信度筛选，再用非极大值抑制去掉重叠的框。

## 第二部分 端侧 AI 的生态现状

第一部分的知识在端侧设备上同样成立，差别是资源受限、硬件形态分散，工程路线随之变化。本部分按模型、硬件、引擎、落地与部署的顺序盘点端侧的现状，只看单个设备上的事实。

### 第 6 章 端侧的小型模型

端侧设备资源受限，恰好适合运行细分领域的小模型，它们体积小、只面向单一任务，在有限的内存与算力内就能完成各自的任务。端侧可用的模型因此类别众多，文本、语音、视觉与工业时序等领域各自又细分出一系列任务。

#### 6.1 规模界定

业界没有对小模型的统一定义。论文中常见参数量 7B 以下、5B 以下等说法，各不相同；厂商用词更宽，微软把 3.8B 至 14B 的 Phi 系列也称作 SLM（小语言模型），如 [Phi-4-mini](https://huggingface.co/microsoft/Phi-4-mini-instruct)。这个概念还随时间漂移，GPT-2 时代 1.5B 属于大模型，如今 1.5B 是典型的端侧模型。

本文不沿用这些说法，按端侧设备装得下的标准自行划定调研范围，两类模型的界定如下：

1. **神经网络模型指权重可以下载、参数量不超过 4B、可在边缘设备上独立完成一项任务的模型。** 规模上只设上限、不设下界，几百 KB 的活动检测模型到几十 MB 的语音模型都在内。只提供在线接口、不公开权重的模型不在调研范围内，例如 OpenAI 的 [text-embedding-3-small](https://developers.openai.com/api/docs/models/text-embedding-3-small)，这类模型只能联网调用，无法部署到设备上运行。

2. **传统机器学习模型指按文件体积界定、范围为 KB 到几十 MB 的模型。** 这类模型不适用参数量概念，服务于工业时序异常检测、预测性维护等任务，来自 scikit-learn、XGBoost 等工具的训练产物或专用时序模型。

神经网络模型取 4B 上限的依据有两点：

- 主流模型家族面向端侧的档位到 4B 为止。[Qwen3](https://huggingface.co/collections/Qwen/qwen3) 提供 0.6B、1.7B、4B、8B、14B、32B 六个密集档位，端侧适用性集中在 0.6B 至 4B 三档；Gemma 3 的 [270M](https://huggingface.co/google/gemma-3-270m) 与 1B 被官方定位为面向设备端使用。
- 内存容纳能力。4B 模型 4-bit 量化后文件约 2.2–2.5 GB，8 GB 内存的设备可以容纳；8B 及以上属于工控机与服务器的范畴。

#### 6.2 分类清单

按这一界定，调研了目前开源、适合在端侧使用的模型，专门写成了 [端侧小模型分类清单](edge-small-model-catalog.md)文档。清单分为五大类，类下再按任务细分，整体结构如下，条目链接到清单中对应的位置：

- [文本生成](edge-small-model-catalog.md#1-文本生成模型)
  - [通用对话](edge-small-model-catalog.md#通用对话模型)
  - [代码](edge-small-model-catalog.md#代码模型)
  - [机器翻译](edge-small-model-catalog.md#机器翻译模型)
  - [函数调用与结构化抽取](edge-small-model-catalog.md#函数调用与结构化抽取模型)
- [嵌入、重排与判断](edge-small-model-catalog.md#2-嵌入重排与判断模型)
  - [嵌入](edge-small-model-catalog.md#嵌入模型)
  - [重排](edge-small-model-catalog.md#重排模型)
  - [文本分类与判断](edge-small-model-catalog.md#文本分类与判断模型)
  - [序列标注](edge-small-model-catalog.md#序列标注模型)
- [语音](edge-small-model-catalog.md#3-语音模型)
  - [语音识别](edge-small-model-catalog.md#语音识别)
  - [语音合成](edge-small-model-catalog.md#语音合成)
  - [语音活动检测](edge-small-model-catalog.md#语音活动检测)
  - [关键词唤醒](edge-small-model-catalog.md#关键词唤醒)
  - [声音分类](edge-small-model-catalog.md#声音分类)
  - [说话人识别与分离](edge-small-model-catalog.md#说话人识别与分离)
  - [语音降噪](edge-small-model-catalog.md#语音降噪)
- [视觉与多模态](edge-small-model-catalog.md#4-视觉与多模态模型)
  - [视觉语言](edge-small-model-catalog.md#视觉语言模型)
  - [文档识别](edge-small-model-catalog.md#文档识别模型)
  - [目标检测](edge-small-model-catalog.md#目标检测模型)
  - [图像分类与特征提取](edge-small-model-catalog.md#图像分类与特征提取模型)
  - [分割、深度与人体姿态](edge-small-model-catalog.md#分割深度与人体姿态模型)
  - [图像生成](edge-small-model-catalog.md#图像生成模型)
  - [图像与视频的增强与修复](edge-small-model-catalog.md#图像与视频的增强与修复)
  - [视频理解](edge-small-model-catalog.md#视频理解模型)
- [工业时序与传统机器学习](edge-small-model-catalog.md#5-工业时序与传统机器学习模型)
  - [时序预测基础](edge-small-model-catalog.md#时序预测基础模型)
  - [时序异常检测](edge-small-model-catalog.md#时序异常检测)
  - [表格数据基础](edge-small-model-catalog.md#表格数据基础模型)
  - [传统机器学习工具](edge-small-model-catalog.md#传统机器学习工具)

#### 6.3 未收入清单的类别

还有两类模型真实存在，但权重不开放或没有成型的发布，不满足收录条件。

**决策模型**：2026 年 9 月 TypeSafe AI 发布了名为 Jev 的决策模型，官方称之为 System One 模型。它不生成文本，输入程序状态，直接输出带置信度的结构化决策，承担分类、路由、打分这类判断型任务，官方称速度比 LLM 快 40–200 倍。它目前只通过 API 提供，权重与参数量都不公开，输出判断的功能由清单中[文本分类与判断](edge-small-model-catalog.md#文本分类与判断模型)类的开放模型承担，见[官方公告](https://typesafe.ai/blog/introducing-system-one-models-and-jev)。

**电磁波信号处理模型**：调制识别、频谱感知、信号分类有活跃的研究领域，做法多是把频谱图当作图像套用视觉模型，代表性资源有三处，RadioML 与 OmniSIG 同出 DeepSig 一家，Classidyne 是独立的社区项目：

| 资源 | 维护方 | 性质 | 开放情况 |
| --- | --- | --- | --- |
| [RadioML 系列](https://panoradio-sdr.de/overview-of-open-datasets-for-rf-signal-classification) | DeepSig | 数据集 | 公开下载，附[非商业许可的官方训练示例](https://github.com/radioML/examples) |
| [OmniSIG](https://www.deepsig.ai/omnisig) | DeepSig | 商用软件 | 闭源 |
| [Classidyne](https://github.com/skinnyrad/Classidyne) | skinnyrad | 开源项目 | 代码开放，随仓库附带自训的 RadioNet 权重 |

### 第 7 章 端侧的硬件支持

端侧设备上的加速硬件已经普及，手机与 PC 的处理器把 NPU 做成了标配，边缘设备围绕 NPU 拉开算力谱系，TPU 只有一条产品线到过端侧。板卡与固件设备没有统一的系统服务，软件栈跟着芯片厂商走。跑起来之后，所有设备都要面对内存、散热与系统的运行期约束。

#### 7.1 端侧的加速硬件

第一部分讲过这些加速器的计算原理，这里看它们在端侧设备里的配置情况，各类设备的代表硬件与标称算力如下：

| 设备形态 | 代表硬件 | 加速器与标称算力 | 备注 |
| --- | --- | --- | --- |
| 手机 SoC | Apple A 系列、安卓旗舰 SoC | NPU 集成在 SoC 里 | 苹果自 [A11](https://www.apple.com/newsroom/2017/09/the-future-is-here-iphone-x/) 起每代配神经引擎，当时每秒 6000 亿次运算 |
| PC 处理器 | [骁龙 X Elite](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/What-TOPS-Means-Snapdragon-X-Series.pdf)（45 TOPS）、[Core Ultra 200V](https://www.intel.com/content/www/us/en/support/articles/000099574/processors/intel-core-ultra-processors.html)（48 TOPS）、[Ryzen AI 300](https://www.amd.com/en/partner/articles/ryzen-ai-300-series-processors.html)（50 TOPS）、[M4](https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/)（38 TOPS） | NPU 集成进处理器 | M4 的神经引擎官方称比 A11 快 60 倍；[Copilot+ 电脑](https://www.microsoft.com/en-us/windows/business/devices/copilot-plus-pcs) 以 40 TOPS 的 NPU 为门槛 |
| 边缘盒子与加速模块 | [RK3588](https://www.rock-chips.com/a/en/products/RK35_Series/2022/0926/1660.html)、[Hailo-8](https://hailo.ai/products/ai-accelerators/hailo-8/)、[Jetson Orin Nano](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/) | NPU 做进 SoC 或独立加速模块，6 至 67 TOPS | Orin 家族的高配 AGX Orin 到 275 TOPS |
| 端侧 TPU | [Coral Edge TPU](https://github.com/google-coral/edgetpu)（USB 加速棒与开发板） | 4 TOPS | 软件仓库 2025 年 10 月归档；Google 同月开源的新一代 [Coral NPU](https://developers.google.com/coral/news/announcements) 官方称为面向边缘 AI 的全栈平台，芯片由 Synaptics 等厂商承接 |

SoC 指片上系统，把 CPU、GPU、NPU 等部件集成进同一颗芯片，手机的处理器都是这个形态。PC 处理器上的 NPU 是近几年才铺开的配置，没有这档 NPU 的机器上，推理落在独立显卡或 CPU 上，显卡那边看的是显存容量。

#### 7.2 板卡与固件式设备

一类是板卡，主流平台的软件栈与运转方式如下：

| 平台 | 硬件 | 软件栈 | 运转方式 |
| --- | --- | --- | --- |
| NVIDIA Jetson | Orin、Thor 模组 | [JetPack](https://developer.nvidia.com/embedded/jetpack) 是面向 Jetson 的官方软件栈，把 CUDA、cuDNN、TensorRT 与 AI 框架整体打包，JetPack 7 建立在内核 6.8 与 Ubuntu 24.04 之上 | PyTorch 以 NGC 容器提供；7.2 起正式支持用 Yocto 自建系统，也提供了本地与云端模型统一编排的组件；每个 JetPack 版本对应一份 Ubuntu 与内核 |
| 树莓派 | 树莓派 5 加 AI HAT+（13 或 26 TOPS）与 AI HAT+ 2（40 TOPS），板载 Hailo NPU 经 PCIe 接入 | 系统自带的 rpicam-apps 与 Picamera2 相机框架（[官方文档](https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/accessories/ai-hat-plus.adoc)） | 相机框架自动用 NPU 跑图像识别、目标检测等任务，无需把数据送往云端；早先的 AI Kit 已停产，由 AI HAT+ 接替 |
| 瑞芯微 | RK3588、RK3576、RK3566、RK3568、RK3562 与 RV110x、RV1126B 等 | [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2) 在 PC 上把训练模型转换成 RKNN 格式，NPU 内核驱动在 Rockchip 内核源码里开源；语言模型走 [RKLLM](https://github.com/airockchip/rknn-llm) | 板上用 RKNN Runtime 的 C 或 Python 接口推理，语言模型同一套做法，支持 Qwen、Gemma、MiniCPM、SmolLM 等系列；转换时必须指定芯片，换芯片就得重转；[RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) 的模型表逐芯片标注支持情况与帧率，板上示例程序的编译还要求指定版本的交叉工具链（README 推荐 gcc-linaro-6.3.1 等）；RK1808、RV1109 等旧芯片用上一代工具，两代互不兼容 |
| 华为昇腾 | Atlas 系列硬件 | [CANN](https://www.hiascend.com/cann)，官网定位为昇腾异构计算架构 | 软件栈与自家硬件系列配套 |

这些异构设备平台的芯片厂商都提供了一套在 PC 上使用的开发工具链，模型在 PC 上转换，程序也在 PC 上编译，产物是板子上能直接运行的模型文件与程序库，模型和程序库都只能在自家的板子上运行，手机与 PC 上同一个应用换台设备照跑的通用性，在异构设备上不存在。

另一类是固件式设备，微控制器上没有装模型这一步，模型与引擎一起编译进固件。这条路线的代表是 [TFLM](https://github.com/tensorflow/tflite-micro)，全名 TensorFlow Lite for Microcontrollers，一个给微控制器做的开源推理引擎，相当于 LiteRT 的微控制器版本：

- **设备形态**：面向裸机系统、DSP 与微控制器设计，内存预算以几十到几百 KB 计。
- **模型的存放**：经 LiteRT 转换后编译进固件，随固件整体烧录，没有运行时下载，也没有动态加载。
- **支持的架构**：一级支持 Arm Cortex-M（配 CMSIS-NN 与 Corstone）、Cadence Xtensa、Qualcomm Hexagon 与 x86，Arduino、ESP32 等开发板靠社区适配。
- **更新的代价**：引擎与模型固化在同一份固件镜像中，更新模型就是重新烧录。

#### 7.3 运行期的资源与系统约束

推理跑起来之后，系统与硬件层面的约束决定端侧模型的实际规模与体验，每类约束的系统做法与对推理的影响如下：

| 约束 | 系统的做法 | 对推理的影响 |
| --- | --- | --- |
| 内存上限 | iOS 给每个应用设随设备而异的上限，超出即被系统终止（[苹果内存文档](https://developer.apple.com/documentation/xcode/reducing-your-app-s-memory-use)）；安卓可用 largeHeap 选项请求更大的堆，实际限额用 getMemoryClass 查询（[清单文档](https://developer.android.com/guide/topics/manifest/application-element)） | 权重与上下文都驻留内存，模型一大就会撞上上限被系统杀掉 |
| 发热与降频 | iOS 提供[热状态接口](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.property)表示器件发热程度，发热上升时系统降低处理器频率散热 | 推理是持续满载的计算，设备又没有风扇，长对话的出字速度被降频直接压低 |
| 后台限制 | 安卓的 Doze 与 App Standby 省电模式限制后台应用的行为，要求运行时不被终止的关键任务须用带持续通知的前台服务（[后台工作指南](https://developer.android.com/develop/background-work)） | 长时转录、后台摘要这类任务在手机上要先过这一关 |
| 硬件门槛 | Phi Silica 的 GPU 路线要求 6 GB 以上显存与指定代际以上的显卡，语音识别的 CPU 路线建议 4 个物理核、3 GHz 主频与 32 MB 三级缓存（[Windows AI APIs 的硬件支持表](https://learn.microsoft.com/en-us/windows/ai/apis)） | 同一份接口在不同硬件上可用性不同，Copilot+ 电脑的 NPU 机型预装模型开箱即用 |

这些约束合在一起解释了一个现象。系统厂商把本地模型控制在几十亿参数的量级并用适配器扩展任务，而不是部署更大的模型，端侧的天花板先是内存与散热，其次才是算力。

### 第 8 章 端侧的执行引擎

引擎一侧的端侧现状，一是通用引擎能不能部署到设备上，二是部署之后怎么加速。

#### 8.1 引擎分类清单

端侧引擎的全量盘点专门写成了 [端侧执行引擎分类清单](edge-engine-catalog.md)文档，按平台覆盖、模型文件格式与模型架构三个维度整理，整体结构如下，条目链接到清单中对应的位置：

- [按平台覆盖划分](edge-engine-catalog.md#1-按平台覆盖划分)
  - [覆盖面最宽的引擎](edge-engine-catalog.md#覆盖面最宽的引擎)
  - [覆盖面较窄的引擎](edge-engine-catalog.md#覆盖面较窄的引擎)
  - [绑定单一厂商芯片的引擎](edge-engine-catalog.md#绑定单一厂商芯片的引擎)
- [按模型文件格式划分](edge-engine-catalog.md#2-按模型文件格式划分)
  - [直接加载通用格式的引擎](edge-engine-catalog.md#直接加载通用格式的引擎)
  - [只认自家格式、转换工具公开的引擎](edge-engine-catalog.md#只认自家格式转换工具公开的引擎)
  - [只认生态或厂商内部格式的引擎](edge-engine-catalog.md#只认生态或厂商内部格式的引擎)
- [按模型架构划分](edge-engine-catalog.md#3-按模型架构划分)
  - [实现通用算子面的引擎](edge-engine-catalog.md#实现通用算子面的引擎)
  - [只支持特定架构的引擎](edge-engine-catalog.md#只支持特定架构的引擎)

#### 8.2 通用引擎在设备上的落地

从移植的角度看，通用引擎部署到设备上分两个环节。一是获取，官方提供 ARM64 的现成产物就能在板上直接安装，没有提供就得带着交叉工具链从源码构建；二是加速，CPU 路线各家引擎都通，要用上 GPU 或 NPU 就得接入厂商的驱动与运行库，版本对齐的麻烦随之而来。常用引擎在这两个环节上的情况如下：

| 引擎 | 获取方式 | 加速路径 |
| --- | --- | --- |
| [Ollama](https://docs.ollama.com/linux) | Linux 版按 arm64 发布，一键脚本、systemd 服务与 Docker 三种部署 | ARM 板卡上 CPU 运行 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | 源码构建，交叉编译时要设 `GGML_NATIVE=OFF` | Jetson 走 CUDA，ARM 板卡可选 Vulkan，CPU 兜底 |
| [ONNX Runtime](https://pypi.org/project/onnxruntime/#files) | onnxruntime 与 onnxruntime-gpu 都发布了 manylinux aarch64 的 wheel，pip 直装 | 昇腾与瑞芯微的 NPU 走 CANN、RKNPU 执行提供者，需带厂商 SDK 从源码构建 |
| [LiteRT](https://pypi.org/project/ai-edge-litert/#files) | ai-edge-litert 包有 manylinux aarch64 的 wheel，pip 直装 | GPU 与 NPU 经 delegate 接入 |
| [ncnn](https://github.com/Tencent/ncnn/wiki/how-to-build) | 官方发布包只覆盖安卓、苹果与鸿蒙，[没有 Linux 版](https://github.com/Tencent/ncnn/releases)，板卡上从源码构建；wiki 为 ARM Cortex-A、海思等平台逐个写了交叉编译教程 | Vulkan 后端可用 |
| [MNN](https://github.com/alibaba/MNN) | 源码构建 | CPU 路径带 ARM 汇编优化，覆盖 ARMv7 到 ARMv9，README 另列 RISC-V 路线 |
| [PyTorch](https://download.pytorch.org/whl/cpu/torch/) | CPU 版在官方索引有 aarch64 wheel，Jetson 上用 NGC 容器 | 容器内带匹配版本的 CUDA 与 TensorRT |

两个环节的难度不对称。获取这一环整体不难，有 ARM64 产物的引擎在板上装完即用，需要自行构建的，源码与交叉编译文档也齐全。加速这环差别明显，共同点是 CPU 路径各家引擎都支持；GPU 方面 CUDA 与 Vulkan 已在通用引擎的后端清单里，NPU 方面基本回到厂商路线，RKLLM、CANN 这类栈不用移植，但绑定芯片系列。Jetson 上可以用容器解决，框架连同匹配版本的 CUDA 与 TensorRT 整体打包，免去在板上逐项对齐版本。

### 第 9 章 llama.cpp 的端侧适配与运行

llama.cpp 是纯 C/C++ 实现的语言模型推理引擎，2023 年起步，目标是让 LLM 与多模态模型以最少的前置准备在尽可能广的硬件上运行，本地与云端皆可。底层是自研张量库 ggml，许可为 MIT。GGUF 生态以它为核心，Ollama 等服务建立在它之上。2026 年 11 月发布 [v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1)，从此 llama.cpp 与 ggml 都按语义化版本号管理，公开 C 接口的破坏性变更只在主版本号中体现。

#### 9.1 组成、形态与运行条件

[仓库](https://github.com/ggml-org/llama.cpp)的主产品是 llama 库，C 接口在 include/llama.h，命令行工具都是这个库的使用者。核心情况如下：

- **获取方式**：有四种，[一行安装脚本](https://llama.app)、Docker、GitHub releases 的预编译二进制、源码构建。源码构建只要 CMake 加一个 C/C++ 编译器，除可选的 TLS 支持外不依赖系统里的其他库，HTTP、JSON、图像与音频解码都用单头文件库随源码携带。
- **平台支持**：官方支持 Linux、macOS、Windows（x86、x64 与 arm64 都有构建路径）、安卓乃至 IBM Z 大型机（s390x）。
- **运行内存**：主要由量化后的模型文件与 KV cache 决定，后者随上下文长度增长，选小一档量化就能装进更小的设备。
- **基本用法**：装好后 `llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF` 直接从 Hugging Face 拉模型运行，`llama serve` 起一个 OpenAI 兼容的接口服务，并自带网页聊天界面。

端侧集成有两条路：

- **部署现成程序**：命令行与接口服务编译好即可运行。
- **把库链进应用**：llama 库可静态或动态链接，静态构建加 `-DBUILD_SHARED_LIBS=OFF`，接口是 include/llama.h 的 C API，[examples/simple](https://github.com/ggml-org/llama.cpp/tree/master/examples/simple) 是官方给出的最小调用示例。

#### 9.2 模型接入与工具链

引擎只认 GGUF 一种文件格式，safetensors 等原始权重都要先转换才能进入。本地转换靠仓库的转换脚本，[conversion 目录](https://github.com/ggml-org/llama.cpp/tree/master/conversion)按模型架构逐一实现转换模块，一种架构一个模块，已有 130 多个，各自负责把对应架构的原始权重转成 GGUF；不想搭本地环境，Hugging Face 上的 [GGUF-my-repo](https://huggingface.co/spaces/ggml-org/gguf-my-repo) 是官方的在线转换空间，在网页上选定模型仓库即可生成 GGUF 版本。

转换之后的量化与配套加工，[tools 目录](https://github.com/ggml-org/llama.cpp/tree/master/tools)下成套提供：

- quantize 对已有 GGUF 生成各档量化版本；
- imatrix 用代表性文本统计权重重要性，给低比特档位提供校准依据；
- gguf-split 把大文件拆成多段，便于存放与传输；
- export-lora 导出微调适配器。

能接入的模型有多少，由引擎侧的架构清单决定。清单写在源码 llama-arch.cpp 的一张表里，2026 年 12 月读取时有 180 多项；清单外的模型加载即报错，新模型要进引擎，先得有人把它的架构实现进清单。架构数不等于模型数，一种架构对应一个模型家族，家族下的微调与量化版本都能直接运行，仅 Hugging Face 上[带 GGUF 标签的模型仓库](https://huggingface.co/models?other=gguf)就超过 4000 个。

#### 9.3 后端与加速

后端指引擎针对某一种硬件接口写的计算实现，推理的算法是公共的，落到哪类硬件、调哪套接口则要各写一份，一份就是一个后端。llama.cpp 的后端全集在[构建文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)与[端侧执行引擎分类清单](edge-engine-catalog.md)里都可查到，端侧相关的如下：

- **CPU 后端**：自带 SIMD 优化，可再选配 BLAS 加速批量计算，Arm 平台可启用 KleidiAI 微内核（仅 AArch64）。
- **GPU 后端**：macOS 上 Metal 默认启用，Jetson 走 CUDA，ARM 板卡可选 Vulkan。
- **厂商 NPU 路线**：昇腾走 CANN，Intel 的 GPU 与 NPU 走 OpenVINO，骁龙平台有 Hexagon 后端。

后端可以编成动态库在运行时加载，`-ngl` 参数指定放到 GPU 的层数，放不下的层留在 CPU，由此实现部分卸载。

#### 9.4 围绕它的生态

llama.cpp 在 GitHub 上有 13.9 万星与 446 位贡献者，围绕它形成了从同脉项目到上层应用的几层生态：

- **同脉项目**：[whisper.cpp](https://github.com/ggml-org/whisper.cpp) 与 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) 同样以 ggml 张量库为基础，前者做语音识别，后者做扩散模型推理，覆盖 SD、Flux、Wan 等架构。
- **上层应用**：Ollama 的后端是 llama.cpp，在它上面加了模型库与服务层；[LM Studio](https://lmstudio.ai/blog/lmstudio-v0.3.9) 是闭源桌面应用，内置按后端区分的多种 llama.cpp 引擎变体；[Jan](https://github.com/janhq/jan) 开源且完全离线，把 llama.cpp 引擎捆在应用里。
- **语言绑定**：[llama-cpp-python](https://github.com/abetlen/llama-cpp-python) 把库包装成 Python 接口，[月下载约 63 万次](https://pypistats.org/packages/llama-cpp-python)。
- **官方周边**：ggml-org 组织还维护 Mac 菜单栏应用 [Llama-macOS](https://github.com/ggml-org/Llama-macOS)、VS Code 补全插件 [llama.vscode](https://github.com/ggml-org/llama.vscode) 等。
- **模型供给**：官方在 [ggml-org 组织](https://huggingface.co/ggml-org)自行发布 GGUF，安装示例里的 Qwen3.5-0.8B-GGUF 即出自这里；[bartowski](https://huggingface.co/bartowski)、[mradermacher](https://huggingface.co/mradermacher)、[unsloth](https://huggingface.co/unsloth) 等社区转换仓库各有上千个模型，补齐官方没覆盖的档位。

### 第 10 章 端侧的落地与部署

应用拿到推理能力的路径不止一条，引擎可以链进应用自管，也可以交给本机服务或系统服务，或者本地与云端之间分工协作。

#### 10.1 应用获得推理的形态

按引擎进程位置与模型来源划分，应用拿到推理能力有四种形态：

| 形态 | 引擎在哪 | 模型怎么来 | 谁能共用 | 例子 |
| --- | --- | --- | --- | --- |
| 引擎链进应用，模型随包 | 应用进程 | 打进安装包，随应用一起安装更新 | 只有本应用 | [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) 任务把 .task 模型包随应用交付，代码从本地文件加载 |
| 引擎链进应用，模型按需下载 | 应用进程 | 首次运行时从网络下载 | 只有本应用 | ML Kit 的自定义模型可以[随包或从 Cloud Storage 动态下载](https://developers.google.com/ml-kit/vision/object-detection) |
| 本地服务进程 | 独立服务进程 | 服务自己拉取或导入 | 同机所有应用，经网络接口 | [Ollama](https://docs.ollama.com/openai)、[llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)、[LM Studio](https://lmstudio.ai/docs/) |
| 系统模型服务 | 操作系统的系统服务 | 系统统一下载并维护 | 全系统的应用 | 苹果 Foundation Models、安卓 AICore、微软 Windows ML 与 Windows AI APIs |

四种形态的差别集中在内存与存储的复用上。前两种形态应用自管一切，引擎升级与模型更新都随应用发布，一份模型只服务一个应用。后两种把模型变成设备级资源，本地服务常驻一台设备，向所有应用开放接口；系统服务更进一步，由操作系统维护模型并保持更新，应用完全不接触模型文件。

#### 10.2 与云端的协同

端侧推理不必独自承担全部任务，与云端协同是常见形态。端侧快、调用不花钱、数据不出设备，但能力有上限；云端能力强，但有时延、按量计费与隐私顾虑。常用的协同方案有四类：

- **就近升级**：请求先在端侧处理，答不了或需要更高质量时升级云端，手机的系统栈把这做成了现成机制。苹果 [Foundation Models](https://developer.apple.com/documentation/foundationmodels) 的本地模型负责摘要、抽取、改写，强推理与长上下文交给 [Private Cloud Compute](https://security.apple.com/blog/private-cloud-compute/)（PCC）或任意服务端模型，PCC 是苹果把隐私边界延伸到云端的推理设施，对个人数据的计算无状态、不留存，可被外部研究者验证核对；安卓 AICore 在 Gemini Nano 不可用或不支持的设备上自动转云端的 Gemini Flash 或 Pro。
- **级联与路由**：端侧小模型先答，打分或置信度不足再升级云端大模型，这一层在应用手里，系统不代劳。[FrugalGPT](https://arxiv.org/abs/2305.05176) 把它做成 LLM 级联框架，实验显示在保持 GPT-4 水平的同时成本最多降 98%；[RouteLLM](https://arxiv.org/abs/2406.18665) 用人类偏好数据训练路由器，推理时动态决定强弱模型谁接单。
- **推测解码**：云端大模型逐个 token 生成，跨网络调用时每个 token 都要一次往返，时延被网络放大。让端侧小模型先一口气猜出接下来的几个候选 token，打包发给云端，云端一次并行批改，对的直接采用、错的从那里重新生成，多个 token 只花一次往返，[PicoSpec](https://arxiv.org/abs/2603.19133) 等工作在解决两边的等待与配合问题。
- **切分推理**：把模型按层切段，分放到设备、边缘与云端，层间传隐状态，[EdgeShard](https://arxiv.org/abs/2405.14371) 用动态规划决定切段放置并缓存 KV cache 降时延。代价是模型内部状态要出设备，隐私与带宽都受考验。

四类方案的分工粒度不同，就近升级与级联在请求级做决策，推测解码在 token 级，切分在层级；前两类已是现实方案，后两类仍是活跃的研究方向。

## 第三部分 Wasm 相关的 AI 生态

原生推理引擎面向具体操作系统与硬件架构构建；WebAssembly（Wasm）提供了另一种运行形态，程序编译成统一字节码后，装进实现 Wasm 运行时的环境即可执行，既适用于浏览器，也适用于边缘设备上的独立运行时。本部分盘点与 Wasm 相关的 AI 生态，作为面向 Wasm 场景的端侧方案，先概览基本格局与三种方案，再依次分析引擎运行在 wasm 之外、引擎运行在 wasm 之内以及硬件加速的接入。

### 第 11 章 Wasm 的运行机制与生态现状

把模型放进 Wasm 生态，先看清它能在哪些环境里运行，再决定可行的落地方案。

#### 11.1 Wasm 的运行时支持

当前能运行 wasm 的环境分两大生态，浏览器是一类，直接在操作系统上的独立运行时是另一类，两边各自形成了接口体系与 AI 做法。

**浏览器生态。** 浏览器内置 Wasm 引擎，模块由 JavaScript 胶水代码装载，线程、GPU 等导入函数也由胶水提供，接口体系是 Web 标准（WebGPU、WebNN、Web Worker 等）。AI 的常见做法是把引擎编进 wasm、矩阵计算经 WebGPU 或 WebNN 卸载。

**独立运行时生态。** 运行时作为普通程序安装在操作系统上，负责装载模块、对接宿主接口并执行指令，面向边缘与服务端部署，代表有 wasmtime、WAMR 与 WasmEdge；接口体系是 WASI 与组件模型，或运行时自定义接口。AI 做法上，宿主侧推理（wasi-nn 或自定义接口）与引擎编进 WASM 两条路并存。

独立运行时的能力以 wasmtime 与 WAMR 为代表对照。解释、即时编译与提前编译三种执行方式对特性的支持并不对齐，编进 wasm 的引擎用到的特性必须与选定的运行方式逐项对齐，否则模块装不进运行时。

| 运行时 | 执行方式与许可 | SIMD / 宽松 SIMD | 异常处理 | 线程 | 64 位内存 |
| --- | --- | --- | --- | --- | --- |
| [Wasmtime](https://github.com/bytecodealliance/wasmtime) | JIT（Cranelift、Winch）、解释（Pulley）、AOT；Apache 2.0 附 LLVM 例外；[Bytecode Alliance](https://bytecodealliance.org) 项目 | 支持 / 支持（Winch 除外） | 支持（Winch 除外） | 支持，第二梯队；共享内存有已知问题（如池化分配器不支持） | 支持 |
| [WAMR](https://github.com/bytecodealliance/wasm-micro-runtime) | 快/慢两套解释、JIT、AOT；Apache 2.0；面向物联网与边缘 | 默认开启（llvm-jit 与 AOT 原生执行，fast interpreter 经软件模拟也能执行） / 未实现 | 旧版默认关闭、仅解释器；新版未实现 | 默认关闭 | 默认关闭 |

上表以两家官方文档为据，见 [Wasmtime 提案支持表](https://github.com/bytecodealliance/wasmtime/blob/main/docs/stability-wasm-proposals.md)与 [WAMR 支持文档](https://github.com/bytecodealliance/wasm-micro-runtime/blob/main/doc/stability_wasm_proposals.md)；WAMR fast interpreter 能加载执行 SIMD 模块一项出自源码与宿主实测。

#### 11.2 三种落地方案

按推理引擎是否编进 wasm、矩阵计算由谁承担划分，共有三种方案：

| 方案 | 谁来算 | 模型是否过线性内存 | 典型例子 |
| --- | --- | --- | --- |
| 引擎在宿主侧 | 宿主原生引擎及可用硬件后端 | 视加载方式而定：按字节加载过内存，按名字加载由宿主直读 | [wasi-nn](https://github.com/WebAssembly/wasi-nn)、[Spin](https://github.com/spinframework/spin) 推理接口 |
| 引擎和计算都在 wasm 内 | CPU（含 SIMD，多线程看宿主能力） | 是，模型字节需载入线性内存 | [Cactus](https://huggingface.co/Cactus-Compute/cactus) 的 wasm 与 WASI 组件、[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) 的 WASI 构建 |
| 引擎在 wasm 内，重计算交由宿主 | 控制流在 wasm，矩阵算子经宿主接口走 GPU 或 NPU | 是，由引擎载入后再向宿主接口提交权重与张量 | [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html) 经 WebGPU 卸载 |

三种方案各自的优缺点如下。

**引擎在宿主侧：**

优点：

- **原生引擎与硬件后端**：直接动用宿主的引擎与各类硬件后端，算力不受 wasm 执行方式影响；
- **有的场景模型可不占线性内存**：可按名字加载、由宿主直读。

缺点：

- **宿主逐引擎适配**：宿主要集成引擎并与之绑定，每个引擎都要单独做插件与适配层，引擎二进制按平台分别出包；
- **跨沙箱调用开销**：每次调用引擎都要跨沙箱边界，越界检查与调用转发都要付成本。

**引擎和计算都在 wasm 内：**

优点：

- **跨平台交付**：一份产物跨架构与操作系统，宿主不装推理引擎、不为单个引擎做适配；
- **升级即换模块**：引擎更新随模块发布，不经宿主发版；
- **故障隔离在实例内**：故障出不了实例，宿主进程不受影响。

缺点：

- **线性内存与设备容量受限**：模型字节须先载入线性内存，浏览器场景还要先下载到访问者设备，能跑的规模以设备资源为上限；
- **算力与启动受执行方式影响**：解释与编译的算力差距直接放大在矩阵运算上，大模块也拉长即时编译在装入时的耗时与内存占用；提前编译能改善启动与内存，代价是产物绑定平台与 CPU 特性；
- **引擎自身体积**：不算模型权重，引擎 .wasm 从 1.24 MB 到 29.5 MB 不等；
- **多路径构建与模型绑定**：同一份源码面向不同环境要维护多条构建路线，有的引擎按模型编译 wasm，换模型须重新构建。

**引擎在 wasm 内，重计算交由宿主：**

优点：

- **跨平台交付保留**：引擎仍按一份 wasm 产物交付；
- **算力不受执行方式影响**：矩阵计算交给宿主的 GPU 或 NPU，浏览器一侧的 WebGPU 已是可用通道。

缺点：

- **硬件通道取决于宿主接口**：浏览器有 WebGPU 与 WebNN，非浏览器环境没有标准的硬件接口；
- **覆盖不全回落 CPU**：接口覆盖不全时，放不下的部分仍回落 CPU。

整体上，越把引擎放进 wasm，交付与隔离的收益越大，资源与算力的约束也越紧；越靠近宿主，算力越充裕，与宿主的绑定也越深。

### 第 12 章 引擎运行在 wasm 之外

引擎与推理都放在宿主侧，wasm 程序经接口调用宿主的原生引擎。现有带 AI 能力的运行时（WAMR、WasmEdge、Wasmtime）与宿主框架（Spin）都支持通过接口把宿主侧的原生执行引擎暴露给 wasm。

#### 12.1 宿主侧推理的两种接口

接口有两条路，一条是标准提案 wasi-nn，另一条是宿主自定的接口。

标准提案 [wasi-nn](https://github.com/WebAssembly/wasi-nn) 目前停在 Phase 2，尚未进入任何已发布的 WASI 规范版本，现行接口为组件模型 WIT 资源形态的 wasi:nn@0.2.0-rc-2024-10-28（[接口文件](https://github.com/WebAssembly/wasi-nn/blob/main/wit/wasi-nn.wit)）。

现行接口（world ml）由四个部分组成，各自含义与用途如下：

- **tensor（张量封装）**：推理的全部输入和输出都封装成 tensor 资源，构造时传入三项信息，分别是维度列表 tensor-dimensions（`list<u32>`，数组长度即张量阶数）、元素类型 tensor-type（FP16、FP32、FP64、BF16、U8、I32、I64 七种）和按行主序排列的原始字节数组 tensor-data（`list<u8>`），通过 dimensions()、ty()、data() 读取。它用统一的字节加元信息结构屏蔽不同宿主引擎内部的张量表示差异。
- **graph（模型加载与会话创建）**：graph 资源代表已载入宿主后端的可执行模型，提供两条加载入口。load(builder, encoding, target) 接收字节缓冲区数组（`list<list<u8>>`，用数组是为了兼容 OpenVINO 等把计算图结构与权重分文件存放的格式）、模型编码（openvino、onnx、tensorflow、pytorch、tensorflowlite、ggml、autodetect 七种）和期望的执行目标（cpu、gpu、tpu）；load-by-name(name) 只传一个名字字符串，模型存放位置、名称解析与缓存方式完全由宿主自定。加载成功后调用 init-execution-context() 创建一次推理会话。
- **inference（单次前向计算）**：会话对象 graph-execution-context 只有一个方法 `compute(inputs: list<named-tensor>) -> result<list<named-tensor>, error>`，每个张量附带节点名（`tuple<string, tensor>`）以对准模型的输入输出端口。一次 compute 对应一次完整前向计算并一次返回全部输出张量，接口本身没有流式输出，语言模型逐 token 生成需要循环调用或依赖运行时自行扩展。
- **errors（错误回报）**：error 资源提供统一错误码 code()（invalid-argument、invalid-encoding、timeout、runtime-error、unsupported-operation、too-large、not-found、security、unknown 九类，其中 security 表示权限不足、如无权访问硬件特性）以及字符串 data()，用来把具体宿主后端的错误原文透传给程序。

这套接口直接决定了数据流向。输入输出张量以及按字节加载的模型都要经过线性内存，受单实例 4 GB 上限约束；按名字加载则让模型绕开线性内存，允许打开哪些模型收归宿主控制。

WAMR 与 wasmtime 对 wasi-nn 的支持现状如下：

| 运行时 | 接口版本 | 可用后端 | 模型进入 |
| --- | --- | --- | --- |
| [WAMR](https://github.com/bytecodealliance/wasm-micro-runtime/blob/main/core/iwasm/libraries/wasi-nn/README.md) | 停在原版 wasi_ephemeral_nn，功能默认关闭 | OpenVINO、ONNX Runtime、TensorFlow Lite、llama.cpp，首次加载时自动选定，之后固定单一后端 | 按名字加载四后端均支持，名字作宿主文件路径打开；按字节加载 llama.cpp 后端不支持 |
| [Wasmtime](https://github.com/bytecodealliance/wasmtime-wasi-nn) | 原版与 2024 年 10 月新版都支持 | OpenVINO、ONNX Runtime、PyTorch、WinML，由编译特性控制，默认开启 OpenVINO 与 WinML | 按字节与按名字都支持，按名字查宿主预登记的模型表 |

两家的关键差别在于，只有 wasmtime 跟进了新版接口，按新版写的程序在 WAMR 上无法运行；WAMR 也不支持组件模型，WASI 停在 preview 1，wasmtime 则 preview 1、2、3 全部实现。wasmtime 的实现已迁到独立仓库 [wasmtime-wasi-nn](https://github.com/bytecodealliance/wasmtime-wasi-nn)，未发布到 crates.io，宿主以 git 依赖引用。

wasi-nn 的 GPU 能力由后端自带，例如 onnx-cuda 特性打开 ONNX Runtime 的 CUDA 执行提供者，就是 NVIDIA GPU 的通道；load 时传入的执行目标参数只是声明，实际分派发生在后端内部。

标准提案之外，部分宿主框架自定了更高层的接口。[Spin](https://github.com/spinframework/spin) 不用 wasi-nn，在组件接口里提供 infer、infer_with_options、generate-embeddings 三个语言模型操作，程序只传模型名和提示词、取回文本或向量，不接触张量，本地推理由 [candle](https://github.com/huggingface/candle)（可选 Metal 与 CUDA）承担，也可经 HTTP 调用 OpenAI 兼容服务。

### 第 13 章 引擎运行在 wasm 之内

引擎本身能否以 wasm 产物交付，是它与宿主侧推理并行的另一条路。

#### 13.1 wasm 产物的目标环境

wasm 产物按目标环境分三类，装载方式与识别特征如下：

| 环境 | 装载方式 | 识别特征 |
| --- | --- | --- |
| 浏览器与 Node.js | JavaScript 胶水代码 | 模块导入函数由胶水代码提供；是否两边通用因库而异，例如 ONNX Runtime 两边都支持，但 Node.js 下只有单线程 wasm 后端 |
| WASI preview 1 | 支持 WASI 的运行时 | 核心模块，系统函数导入固定为 wasi_snapshot_preview1 |
| WASI preview 2 组件 | 支持组件模型的运行时 | 按带版本号的接口名导入，例如 wasi:cli/stdout@0.2.12 |

#### 13.2 引擎如何编译成 wasm

把推理引擎源码编译成 wasm 后，程序不再依赖宿主里的推理后端。这一路线覆盖两种落地形态。一种是**引擎和计算都在 wasm 内**，算子全部跑在 CPU 与 SIMD 上；另一种是**引擎在 wasm 内，重计算交由宿主**，引擎在 wasm 中管理计算图，把矩阵运算经 WebGPU、WebNN 或 wasi:webgpu 等宿主接口卸载到 GPU 或 NPU。两种形态共用同一套编译工具链与产物形态，差别只在矩阵运算在哪执行，前者落在沙箱内的 CPU，后者经宿主接口落到 GPU 或 NPU。

C 与 C++ 引擎有两条编译路线，面向浏览器与 Node.js 用 Emscripten，面向 WASI 用 wasi-sdk。两者都基于 Clang 与 LLVM，差异在系统调用由谁提供，移植工作主要落在线程、异常处理与内存配置上。

**浏览器与 Node.js（Emscripten）。** 通过 emcmake cmake 构建，与引擎相关的关键开关有四类：

| 能力 | 开关 | 说明 |
| --- | --- | --- |
| SIMD | -msimd128 | 同时开启自动向量化；x86 SSE 代码可经 -msse、-msse2 等开关编过去 |
| 线程 | -pthread（编译与链接均需加） | 基于浏览器共享内存，要求页面配置跨域隔离响应头 |
| 异常处理 | -fexceptions 或 -fwasm-exceptions | 默认关闭；前者由 JS 实现，兼容性好但开销大；后者用 wasm 异常指令，体积与性能开销小但非所有引擎支持 |
| 内存与导出 | -sALLOW_MEMORY_GROWTH=1、-sMAXIMUM_MEMORY、-sINITIAL_MEMORY、-sEXPORTED_FUNCTIONS | 默认堆仅 16 MiB，装不下模型；sherpa-onnx 将初始内存设为 512 MB 并用 -sEXPORTED_FUNCTIONS 导出 C 函数 |

**WASI（wasi-sdk）。** wasm 程序碰不到操作系统，C 与 C++ 引擎编译成 WASI 时，系统调用要换成 WASI 接口，这件事由 [wasi-sdk](https://github.com/WebAssembly/wasi-sdk) 完成。它是 Clang、LLVM 与 wasi-libc 的预构建包，程序链接 wasi-libc 后，文件、时钟这类系统调用变成模块的 WASI 导入，由装入它的运行时实现。SDK 提供 wasm32-wasip1（默认的 preview 1 核心模块）、wasm32-wasip2（preview 2 组件模型）、wasm32-wasip3 与 wasm32-wasip1-threads 四个编译目标。C++ 异常默认关闭，开启须加 -fwasm-exceptions 等参数，开启后的模块使用新版异常指令，能否装进运行时取决于运行时的支持，Wasmtime 需加 -W exceptions=y，WAMR 尚未实现，llama.cpp 的 WASI 构建因此跨运行时迁移困难。

**组件模型的封装。** 各语言拿到组件产物的路径不完全相同。Rust 1.82 起自带原生 wasm32-wasip2 目标，配合 [wit-bindgen](https://github.com/bytecodealliance/wit-bindgen) 生成的绑定，一次构建即产出组件；C 与 C++ 用 wasi-sdk 的 wasm32-wasip2 或 wasip3 目标也能在链接时直接产出组件，接口是标准的 wasi:cli 命令。要暴露自定义接口的组件则多一步封装，先用 wasi-sdk 按 preview 1 编出核心模块（Go 用原生工具链的 wasip1 目标），由 wit-bindgen 生成接口绑定，再经 [wasm-tools](https://github.com/bytecodealliance/wasm-tools) 配适配器封装成组件；Go 的绑定由 wit-bindgen-go 生成。

#### 13.3 各家引擎的 wasm 产物

下表文件大小取自 2026 年 12 月的发布包，同时标明产物是纯 CPU 计算还是支持卸载到宿主 GPU 或 NPU。

| 引擎 | 实现语言与许可证 | 模型文件格式 | 目标环境 | 工具链 | 产物、大小与计算方式 |
| --- | --- | --- | --- | --- | --- |
| [ONNX Runtime](https://www.jsdelivr.com/package/npm/onnxruntime-web) | C++，MIT | ONNX | 浏览器、Node.js | Emscripten | 基础版 ort-wasm-simd-threaded.wasm 约 14.8 MB（CPU）；含 WebGPU 与 WebNN 卸载的 jsep 版约 29.5 MB；另有 asyncify 版约 28.7 MB、jspi 版约 17.9 MB |
| [LiteRT.js](https://www.jsdelivr.com/package/npm/@litertjs/core) | C++，Apache 2.0 | .tflite | 浏览器 | Emscripten | 默认约 11.1 MB、compat 约 10.9 MB、jspi 约 12.6 MB、threaded 约 11.2 MB；支持经 WebGPU 与 WebNN 卸载 |
| [MediaPipe](https://www.jsdelivr.com/package/npm/@mediapipe/tasks-vision) | C++，Apache 2.0 | .tflite 或 .task 模型包 | 浏览器 | Emscripten | vision_wasm_internal.wasm 约 14.9 MB，内置 LiteRT 运行时 |
| [NCNN](https://github.com/Tencent/ncnn/wiki/how-to-build) | C++，BSD 3-Clause | param 与 bin | 浏览器 | Emscripten | 预编译包分 webassembly 与 webassembly64；自编可选无扩展、SIMD、线程、SIMD 加线程四种（CPU） |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/blob/master/wasm/wasm-common.cmake) | C++，Apache 2.0 | ONNX | 浏览器、Node.js | Emscripten | 按识别、合成、唤醒、活动检测等功能分别构建，初始内存设为 512 MB（CPU） |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp/blob/master/examples/whisper.wasm/README.md) | C++，MIT | ggml 的 .bin | 浏览器 | Emscripten | whisper.wasm 示例，用 128 位 SIMD（CPU），默认以 base64 并进 JS 文件 |
| [ExecuTorch](https://github.com/pytorch/executorch/blob/main/extension/wasm/README.md) | C++，BSD 3-Clause | .pte | 浏览器 | Emscripten（固定 4.0.19） | 提供 JavaScript 接口的实验性 C++ 库，支持 CPU 与 WebGPU 卸载 |
| [MLC-LLM](https://github.com/mlc-ai/mlc-llm/blob/main/web/README.md) | C++，Apache 2.0 | MLC 格式（按模型编译） | 浏览器 | Emscripten | 运行时以 LLVM 字节码交付，编译模型时并入该模型的 wasm，经 WebGPU 计算 |
| [burn](https://github.com/tracel-ai/burn) | Rust，MIT 或 Apache 2.0 | safetensors 与 PyTorch 权重 | 浏览器 | Rust 标准编译目标 | Flex 后端跑 CPU，WGPU 后端走 WebGPU |
| [tract](https://github.com/sonos/tract) | Rust，MIT 或 Apache 2.0 | ONNX 与 NNEF | 浏览器、WASI | Rust 标准编译目标 | 支持浏览器与 WASI 两种 CPU 部署 |
| [Cactus](https://github.com/cactus-compute/engine) | C++，MIT | .cact | 浏览器、Node.js、WASI preview 2 | Emscripten；wasi-sdk 加 wit-component | [cactus.wasm](https://huggingface.co/Cactus-Compute/cactus/tree/main/releases/4.2.2/wasm) 约 1.4 MB；[cactus.component.wasm](https://huggingface.co/Cactus-Compute/cactus/tree/main/releases/4.2.2/wasm-component) 约 4.8 MB（纯 CPU） |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | C++，MIT | GGUF | WASI（另含浏览器 WebGPU） | wasi-sdk | WASI 构建覆盖库与 simple 示例（CPU）；另有面向 wasi:webgpu 与浏览器的 GPU 路径 |

表里面向非浏览器环境给出官方部署路径的只有 tract、Cactus 与 llama.cpp 三家，其余引擎的官方 wasm 产物全部面向浏览器与 Node.js；这三家也是能把源码链接 wasi 编出组件模型 wasm 的引擎，tract 走 Rust 的原生 wasip2 目标，llama.cpp 用 wasi-sdk 的 wasip2 目标直接链接出组件，Cactus 用 wasi-sdk 编核心模块再封装。这说的是官方路径的有无，不是引擎能力的边界，其余引擎没出现在这里，只是官方没有提供 WASI 路径。

这三家引擎的 wasm 形态已在 wasmtime 和 wamr 的宿主环境逐一验证。

能不能编出 WASI 产物，判据是有没有浏览器专属依赖，即代码里用到了只在浏览器环境才存在的接口：

- **Emscripten 专属接口**：webgpu.h 把 GPU 调用转发到浏览器的 JavaScript，ONNX Runtime 的 jsep 版与 ExecuTorch 的 WebGPU 路径靠它；EM_ASM 在 C/C++ 源码里内嵌 JS 片段；网络请求经 JS 的 fetch 发出。
- **浏览器存储的文件系统**：Emscripten 的文件系统跑在内存里，持久化靠挂载 IDBFS 或 OPFS，背后是浏览器的 JS API，wllama 的模型缓存就是这么做的，与 WASI 的预打开目录互不相通。
- **线程与异步的浏览器机制**：Emscripten 的 pthread 编成 Web Worker 加共享内存，页面还要配跨域隔离响应头；ASYNCIFY 与 JSPI 的异步变换依赖 JS 引擎配合。

这些接口的实现者是浏览器的 JS 引擎，WASI 运行时里没有对应物。引擎核心只要只用标准库与 POSIX 接口，或本身是 Rust 项目，就能用 wasi-sdk 或 Rust 标准目标编出 WASI 产物与组件，llama.cpp 是同时维护浏览器路线与 WASI 构建的现成先例。上游普遍不提供这条路径，原因在收益而非可行性，编出来 GPU 要么改走 wasi:webgpu（主流运行时尚未实现）要么降为纯 CPU，线程与异步同样要降级；随版本发布 wasm 制品的目前只有 Cactus。

### 第 14 章 Wasm 的硬件加速接入

推理依赖 CPU 的向量指令与多核、GPU、NPU 三类硬件加速。wasm 程序无法直接触及这些硬件，每一条路径都必须过宿主接口，且浏览器与非浏览器分属两套接口体系。

#### 14.1 CPU：SIMD

[SIMD 提案](https://github.com/WebAssembly/simd)增加了 128 位向量类型与向量指令，可按 16×8 位、8×16 位、4×32 位或 2×64 位分段并行运算。是否生成 SIMD 指令在编译时决定，llama.cpp 的 WASI 构建配方即开启 -msimd128；编进模块后还要看运行时接不接得住，wasmtime 与 WAMR 的支持如下。

| 运行时 | 128 位 SIMD | 宽松 SIMD |
| --- | --- | --- |
| [Wasmtime](https://github.com/bytecodealliance/wasmtime) | 支持 | 支持，Winch 后端除外 |
| [WAMR](https://github.com/bytecodealliance/wasm-micro-runtime) | 默认开启；llvm-jit 与 AOT 原生执行，fast interpreter 经软件模拟也能加载执行、速度明显偏慢，classic interpreter 与 fast-jit 不支持 | 未实现 |

WAMR 的限制落在执行方式上，跑带 SIMD 的引擎模块可选 llvm-jit、AOT 与 fast interpreter，其中 fast interpreter 以软件模拟执行、只够功能验证，要性能仍须 llvm-jit 或 AOT；配套 wamrc 生成 AOT 制品时，128 位 SIMD 默认仅对 x86-64 与 aarch64 目标开启。

[宽松 SIMD](https://github.com/WebAssembly/relaxed-simd/blob/main/proposals/relaxed-simd/Overview.md)在 SIMD 之上增加了三类依赖硬件实现的指令（整数输入解释如 4 维点积、浮点越界与 NaN 处理、乘加融合与求和归约等精度或顺序差异），以贴近硬件的速度换取跨平台确定性，相同输入在不同运行时上可能得到不同结果。该特性已并入 Wasm 3.0，但并非所有运行时都已实现，引擎一旦编入宽松 SIMD 指令就会收窄可运行的宿主范围。

#### 14.2 CPU：多线程

[线程提案](https://github.com/WebAssembly/threads)只提供共享线性内存与原子操作，建线程与等线程由宿主负责。运行时一侧，wasmtime 支持该提案但列在第二梯队，共享内存存在已知问题，池化分配器不支持共享内存；WAMR 默认关闭，构建期打开 WAMR_BUILD_SHARED_MEMORY 或 WAMR_BUILD_LIB_PTHREAD 才具备。

**WASI 运行时**有三种建线程途径，外加默认不支持：

| 途径 | 编译方式 | 支持的运行时 | 状态 |
| --- | --- | --- | --- |
| 默认 | wasm32-wasip1 / wasip2 / wasip3 | 全部 | 创建线程报错，阻塞等待条件变量导致程序异常终止 |
| [wasi-threads 提案](https://github.com/WebAssembly/wasi-threads) | wasm32-wasip1-threads 或 [wasi-sdk-pthread.cmake](https://github.com/WebAssembly/wasi-sdk/blob/main/wasi-sdk-pthread.cmake)，pthread 由 wasi-libc 实现 | WAMR 新实现、Wasmtime、toywasm | 提案自述为遗留方案，仅为只支持preview 1 的引擎保留 |
| 运行时自带 pthread | WAMR 旧实现把 pthread 直接做成宿主函数，模块不可链接 wasi-libc 的 pthread | 仅 WAMR | 与 wasi-threads 模块不通用，换实现须重编 |
| 组件模型协作式多线程 | wasi-sdk 实验性系统目录，目标 wasm32-wasip3 | Wasmtime（加 -W component-model-threading） | 实验性、默认关闭；wasi-sdk 文档计划在 2026 年底前转为默认 |

#### 14.3 GPU

**浏览器**的入口是 [WebGPU](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API)，作为 WebGL 的后继提供通用 GPU 计算，算子以着色器形式执行（如 llama.cpp 的 WebGPU 后端自带一组 WGSL 着色器）。它的核心价值在于跨厂商，ONNX Runtime 的 WebGPU 执行提供者一次构建即可面向底层图形接口支持的各类 GPU，无需用户另装某家厂商的 SDK。实际接入受三条限制：

- **非基线与版本门槛**：MDN 将 WebGPU 标为非基线特性（未在所有常用浏览器普及）且仅限安全上下文。ONNX Runtime 将其 WebGPU 后端标为实验性，支持表仅 Chrome 与 Edge 的 Windows、Android、macOS 打勾，iOS、Safari、Firefox 与 Node.js 均不支持（Windows 需 Chromium 113+，Float16 需 Chrome 121+ 或 Edge 122+）。
- **算子子集回退**：WebGPU 后端只覆盖部分算子，ONNX Runtime 提供让指定节点回退到 CPU 执行的开关。
- **同步代码与异步 GPU 接口的桥接**：引擎 C/C++ 代码通常按同步逻辑编写，而 WebGPU 调用异步返回。Emscripten 给出两种桥接方案：Asyncify 把字节码改写成可暂停恢复的形式，通用性强但会明显增大 wasm 体积（ExecuTorch WebGPU 构建即采用这种方式）；JSPI 借助虚拟机对 JavaScript Promise Integration 的支持，不增加代码体积（wllama 多实例加载即采用 JSPI）。

**非浏览器**有三条接入 GPU 的途径：

| 途径 | 程序看到什么 | 实现方 | 现状 |
| --- | --- | --- | --- |
| 推理交给宿主引擎 | wasi-nn load 的执行目标参数 | WAMR、Wasmtime | 参数只是请求，实际去向取决于后端实现（见下表） |
| 标准 GPU 计算接口 | [wasi:webgpu](https://github.com/WebAssembly/wasi-webgpu)（wasi:webgpu@0.3.0-rc.2），照 WebGPU 规范定义的异步接口 | llama.cpp WASI WebGPU 后端对着它编译（用 p3 工具链） | Phase 2；WAMR 与 Wasmtime 的提案支持文档中均未列出 |
| 宿主自定义函数 | 宿主自行约定的函数 | WAMR [原生函数注册](https://github.com/bytecodealliance/wasm-micro-runtime/blob/main/doc/export_native_api.md) | 模块与宿主绑定，换宿主须重新对接 |

wasi:webgpu 虽未进入 WAMR 与 wasmtime 的官方支持清单，宿主实现已经出现。[wasi-gfx](https://github.com/wasi-gfx/wasi-gfx-runtime) 项目提供这组接口在 Wasmtime 与 jco 上的实现，wasmCloud 的维护方 Cosmonic 在[博客](https://cosmonic.com/blog/wasi-webgpu-webassembly-unleashed)里写明 wasmCloud 已集成它，组件在 wasmCloud 宿主上可用 GPU，底层经 wgpu 对接 Vulkan、Metal 与 D3D12，集成测试以真实组件走通了着色器计算。文章把这层接口的意义概括为 WebGPU 之于 GPU 相当于 Wasm 之于 CPU，AI 推理、服务端渲染与科学计算被列为典型用途。

走 wasi-nn 时，执行目标参数只是程序提出的声明，传入 gpu 或 tpu 后的实际去向因运行时和后端而异：

| 运行时 | 后端 | 执行目标参数的实际去向 |
| --- | --- | --- |
| WAMR | OpenVINO | 只接受 cpu，传 gpu 或 tpu 报参数错误 |
| WAMR | ONNX Runtime | 只接受 cpu |
| WAMR | TensorFlow Lite | 接受 cpu、gpu、tpu；gpu 仅在编译打开 GPU 开关时生效，否则回退 CPU |
| WAMR | llama.cpp | 不看这个参数；GPU 卸载由配置项 n-gpu-layers 控制 |
| Wasmtime | OpenVINO | cpu 到 CPU，gpu 到 GPU，tpu 未实现 |
| Wasmtime | ONNX Runtime | cpu 到 CPU；gpu 走 CUDA，未开 onnx-cuda 特性时回退 CPU；tpu 回退 CPU |
| Wasmtime | PyTorch | cpu 到 CPU，gpu 到 cuda:0，tpu 未实现 |
| Wasmtime | WinML（仅 Windows） | cpu 到 CPU，gpu 到 DirectX，tpu 未实现 |

可见一点规律，能否用上 GPU 取决于后端是否编入 GPU 支持以及对应开关或配置是否打开。

#### 14.4 NPU

**浏览器**侧的接口是 [WebNN](https://www.w3.org/TR/webnn/)，W3C 制定的神经网络硬件加速接口（2026 年 11 月 20 日版为候选推荐草案），但不允许页面指定具体设备，创建执行环境只有 powerPreference（default、high-performance、low-power）与 accelerated（默认 true）两个选项，设备类型枚举已从规范移除，实际调度 CPU、GPU 还是 NPU 由浏览器决定。ONNX Runtime Web 的 WebNN 执行提供者仍标实验性，支持表仅 Windows 版 Chrome 与 Edge 打勾且启动时须加 --enable-features=WebMachineLearningNeuralNetwork；LiteRT.js 也声明经 WebGPU 与 WebNN 支持 GPU 与 NPU。

**非浏览器**尚无标准接口。wasi-nn 虽设了 tpu 目标，但 WAMR 与 wasmtime 的后端里没有一处将其直接对应到 NPU（报错、回退 CPU 或未实现），只有 WAMR 的 TensorFlow Lite 后端留了口子，编译时开启外部代理库开关并指定库路径，传 tpu 时加载该代理库。wasi:webgpu 只面向 GPU。QNN、RKNN、CANN、Vitis AI 等厂商 NPU SDK 都在宿主进程侧，wasm 没有直接通道，只能依赖宿主引擎编入对应后端。
