# 端侧小模型分类清单

本文按任务类别盘点适合端侧部署的小模型，逐类给出代表性模型家族的档位、许可证与备注，并附各类的发展趋势。收录口径为参数量 4B 以下、不设下界，口径的依据与模型文件格式、下载渠道、许可证的知识见 [边缘 AI 生态](edge-ai-ecosystem.md)。文中信息截至 2026 年 12 月。

## 目录

- [1. 文本生成模型](#1-文本生成模型)
- [2. 嵌入、重排与判断模型](#2-嵌入重排与判断模型)
- [3. 语音模型](#3-语音模型)
- [4. 视觉与多模态模型](#4-视觉与多模态模型)
- [5. 工业时序与传统机器学习模型](#5-工业时序与传统机器学习模型)

## 1. 文本生成模型

文本生成模型接收文字、输出文字，承担对话问答、执行指令、调用工具、补全代码、翻译等任务。

### 通用对话模型

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 上下文 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Qwen3](https://huggingface.co/collections/Qwen/qwen3) | 阿里，2025 年 4 月 | 0.6B、1.7B、4B | Apache 2.0 | 32K，可扩展至 128K | 工具调用强，支持思考与普通双模式 |
| [Qwen3.5 Small](https://huggingface.co/collections/Qwen/qwen35) | 阿里，2026 年 3 月 | 0.8B、2B、4B（另有 9B） | Apache 2.0 | 256K | 全系带视觉编码器，原生工具调用；之后的 Qwen3.6、Qwen3.8、Qwen4 都只有大尺寸型号，没有 4B 以下的档位 |
| [Gemma 3](https://huggingface.co/collections/google/gemma-3-release) | 谷歌 | 270M、1B、4B | 自定义条款 | 128K | 1B 为纯文本，4B 起带视觉；在 Hugging Face 下载需提交申请，由人工审批 |
| [Gemma 4](https://huggingface.co/collections/google/gemma-4) | 谷歌，2026 年 | E2B、E4B | Apache 2.0 | 128K | 原生支持文本、音频、视觉、视频 |
| [LFM2 / LFM2.5](https://huggingface.co/LiquidAI) | Liquid AI | 230M、350M、700M、1.2B | LFM Open License v1.0 | 32K | 为端侧设计的自研架构，LFM2.5 含思考模式变体 |
| [SmolLM2](https://huggingface.co/collections/HuggingFaceTB/smollm2) | Hugging Face | 135M、360M、500M、1.7B | Apache 2.0 | 8K | 超轻量档，适合简单任务 |
| [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Hugging Face，2025 年 7 月 | 3B | Apache 2.0 | 64K，可扩展至 128K | 六语言，双模式推理，支持工具调用 |
| [Phi-4-mini](https://huggingface.co/collections/microsoft/phi-4) | 微软 | 3.8B | MIT | 128K | 有推理加速变体；据报道 Edge 浏览器内置模型已换为 2.3B 的 Aion Instruct |
| [Nemotron Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | NVIDIA，2026 年 3 月 | 4B | NVIDIA 开放模型许可 | 262K | 混合 Mamba 架构，面向 Jetson 等边缘硬件 |
| [MiniCPM4](https://github.com/openbmb/MiniCPM) | OpenBMB | 0.5B（另有 8B） | Apache 2.0 | 32K（4.1 版 64K） | 中英双语强，国内渠道同步发布 |

补充说明：

- **SmolLM**：开放程度最彻底的一族，权重、训练数据、训练代码全部公开。这意味着可以审计它学过什么，也最容易复现和微调，对许可证有严格要求时是首选。
- **Gemma 4 小档**：型号名里的 E 指有效参数——E2B 总参数 5.1B，运行时实际参与计算约 2.3B；E4B 总参数 8B，有效约 4.5B。它靠共享层间嵌入把大模型的容量装进小模型的内存占用，选型时内存按有效参数预留即可。
- **LFM2**：架构不是主流的 Transformer，而是 Liquid AI 自研的混合结构，官方称同等体积下出字更快、内存更省。但许可证设了年营收 1 亿美元的门槛，超过的机构商用需另行购买授权，产品化之前要先确认。
- **MiniCPM4**：面向中文场景优化，中英双语表现是强项；用稀疏注意力加快长文本处理，官方称最高可加速 7 倍。模型在 ModelScope 与国际渠道同步发布，国内获取方便。

### 代码模型

端侧代码补全常用 [Qwen2.5-Coder](https://huggingface.co/collections/Qwen/qwen25-coder)（2024 年 11 月发布），共 0.5B 到 32B 六档，小档上下文 32K。可自由商用的只有 0.5B 和 1.5B 两档（Apache 2.0）；3B 档为 Qwen Research 许可证，仅限研究用途。新一代 Qwen3-Coder 官方只发布了大尺寸模型，没有面向端侧的小档。

### 机器翻译模型

机器翻译模型把一种语言的文字翻译成另一种语言，下表是其中下载量较高的几个模型家族。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [T5](https://huggingface.co/google-t5/t5-small) | Google，2022 年 3 月 | small 61M | Apache 2.0 | 多任务模型也能翻译，月下载约 1536 万次居翻译类之首 |
| [OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en) | 赫尔辛基大学 | 一个语言对一个仓库，权重约 298MB（约 7400 万参数） | 中英对为 CC-BY 4.0，部分语对为 Apache 2.0 | 1000 多个语言对仓库；月下载英俄对约 48 万次、中英对约 11 万次 |
| [NLLB-200 蒸馏版](https://huggingface.co/facebook/nllb-200-distilled-600M) | Meta，2022 年 7 月 | 600M | CC-BY-NC 4.0 | 200 种语言互译，非商业；月下载约 58 万次 |
| [IndicTrans2](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) | AI4Bharat，2023 年 9 月 | 200M | MIT，登记后下载 | 覆盖 22 种印度语言，月下载约 35 万次 |
| [混元翻译](https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF) | 腾讯，2025 年 12 月 | 1.8B | 未标注许可证 | 提供 GGUF 版本，月下载约 34 万次 |

### 函数调用与结构化抽取模型

函数调用模型把自然语言指令和工具定义一起输入，输出工具名与参数组成的调用请求，而不是一段话。结构化抽取是同一能力的另一种用法，把非结构化文本直接转成 JSON 字段。设备上的自动化动作，开关灯、调温控、查天气，都从这一步开始。函数调用已是通用对话模型的标配能力，Qwen3 与 SmolLM3 都原生支持，专用模型的价值在于把参数压到三亿以下，几十 MB 的体积就能常驻设备。代表性家族如下：

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [needle](https://huggingface.co/Cactus-Compute/needle3) | Cactus，2026 年 3 月起 | 26M、45M、未公布（三代） | 一代 MIT，二三代 Apache 2.0 | 三代另做文本嵌入，量化后单文件 33.7 MB，月下载约 24 万 |
| [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it) | 谷歌，2025 年 10 月 | 270M | 自定义条款，需人工审批 | Gemma 3 270M 的函数调用微调版 |
| [xLAM](https://huggingface.co/Salesforce/xLAM-2-3b-fc-r) | Salesforce，2024 年 7 月起 | 1B、3B | CC-BY-NC 4.0 | 专为函数调用训练的系列，小档之外另有多档大尺寸 |

补充说明：

- **needle 家族**：不用主流 Transformer 的前馈层，代之以 n-gram 查找表与 Hadamard MLP，这是它能压到几十 MB 的原因。一代是 Gemini 工具调用能力的蒸馏产物，二代扩展到设备操控，加入语法约束解码、校准置信度与大工具目录检索，三代再加文本嵌入。部署面从手机、单片机一直到浏览器，提供 WASI 组件形态。
- **FunctionGemma**：模型卡设人工审批，谷歌在 LiteRT 社区另发布了针对手机动作的微调版。
- **xLAM**：小档许可证全部是非商业条款，商用前要逐档核对。

### 文本模型发展趋势

1. 全模态化：新一代小尺寸普遍自带视觉甚至音频输入，如 Qwen3.5 Small 全系带视觉编码器、Gemma 4 小档原生支持音视频。文本模型与多模态模型的边界正在模糊。
2. 长上下文下沉：128K 到 256K 的上下文窗口已经普及到 4B 以下。对比同样来自 Hugging Face 的两代模型更直观：SmolLM2 只有 8K，一年后的 SmolLM3 已到 128K。
3. 许可证分化：Apache 2.0 与 MIT 是主流，但存在例外，如 LFM 的年营收门槛、Qwen2.5-Coder 3B 档仅限研究用途。oortcloud 作为商业产品帮客户把模型交给用户时，许可证必须逐型号核对。
4. 翻译小模型的下载量大：T5-small 月下载约 1536 万次；热门型号里也有非商业许可，NLLB 蒸馏版是 CC 系条款；腾讯的混元翻译提供 GGUF 版本。

## 2. 嵌入、重排与判断模型

嵌入模型把一段文字转换成一组固定长度的数字，这组数字称为向量。意思相近的文字，得到的向量距离也近，因此可以用数学上的距离衡量两段文字是否相关。语义搜索、知识库检索（RAG）、文本去重和分类都依赖这一能力。

重排模型不负责检索。它把一条查询和一篇候选文档成对输入，输出两者的相关程度分数。两者通常配合使用，嵌入模型先从知识库召回几十条候选，重排模型再给这些候选重新排序，把最相关的排在最前面。

判断模型读入文字后不生成本文，只给出结论。分类模型给整段文字定一个类别，例如判断情感倾向、是否为钓鱼邮件；序列标注模型给每个词打一个标签，例如标出人名和地名。这类模型以编码器结构为主，参数量多在 1 亿上下，CPU 就能推理。

### 嵌入模型

表中向量维度指一个向量包含的数字个数。维度越高信息越全，存储和计算开销也越大。

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 上下文 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [BGE](https://huggingface.co/collections/BAAI/bge) | 智源 | 英文与中文各有 small、base、large 三档，24M 至 335M；bge-m3 568M | MIT | 512 token，bge-m3 为 8K token | 向量维度 384 至 1024；中文知识库检索的常用选择，bge-m3 支持 100 多种语言 |
| [Qwen3-Embedding](https://huggingface.co/collections/Qwen/qwen3-embedding) | 阿里，2025 年 6 月 | 0.6B（另有 4B、8B）；多模态版 [Qwen3-VL-Embedding](https://huggingface.co/collections/Qwen/qwen3-vl-embedding) 2B | Apache 2.0 | 32K token | 100 多种语言；多模态版支持文本、图片、截图、视频 |
| [EmbeddingGemma](https://huggingface.co/collections/google/embeddinggemma-2) | 谷歌 | [一代 300M](https://huggingface.co/collections/google/embeddinggemma)，二代 740M | 一代为 Gemma 条款，二代为 Apache 2.0 | 一代 2K token，二代 8K token | 向量维度 768；为手机、笔记本等设备设计，二代支持图像、视频、音频 |
| [GTE](https://huggingface.co/collections/Alibaba-NLP/gte-models) | 阿里达摩院 | gte-multilingual-base 305M，gte-large-en-v1.5 434M | Apache 2.0 | 8K token | 向量维度 768 与 1024；多语言版支持 70 多种语言 |
| [multilingual-e5](https://huggingface.co/collections/intfloat/multilingual-e5-text-embeddings) | 微软 | small 118M，base 278M，large 560M | MIT | 512 token | 向量维度 384 至 1024；约 100 种语言，多语言检索的常用选择 |
| [all-MiniLM](https://www.sbert.net/docs/sentence_transformer/pretrained_models.html) | Hugging Face | L6 23M，L12 33M，mpnet-base 109M；多语言版 118M | Apache 2.0 | 128 至 384 token | 向量维度 384 与 768；月下载量居首，以英文为主，适合短句 |
| [Nomic Embed](https://huggingface.co/collections/nomic-ai/nomic-embed) | Nomic AI | v1.5 137M；[v2-moe](https://huggingface.co/collections/nomic-ai/nomic-embed-v2) 475M，每次推理只用 305M | Apache 2.0 | v1.5 8K token，v2 512 token | 向量维度 768；v1.5 仅支持英文，v2 约 100 种语言 |
| [Arctic Embed](https://huggingface.co/collections/Snowflake/arctic-embed) | Snowflake | 初代 xs 至 l 四档，23M 至 334M；多语言版 v2.0 305M、568M | Apache 2.0 | 初代 512 token，v2.0 为 8K token | 向量维度 384 至 1024；初代以英文为主，v2.0 支持 70 多种语言 |
| [Granite Embedding](https://huggingface.co/collections/ibm-granite/granite-embedding) | IBM | 英文版 47M、149M，多语言版 278M | Apache 2.0 | 英文版 8K token，多语言版 512 token | 向量维度 384 与 768；英文 r2 系列于 2025 年 8 月发布 |
| [Jina Embeddings](https://huggingface.co/jinaai) | Jina AI | v3 572M；v5-omni 986M、1.6B | CC-BY-NC-4.0，非商用 | v3 8K token；v5 8K 至 32K token | 向量维度 768 与 1024；v5 支持图像、音频输入 |
| [Potion](https://huggingface.co/collections/minishlab/potion) | Minishlab | 8M、32M | MIT | 无固定限制 | 静态嵌入，速度快，精度较低 |

补充说明：

- **EmbeddingGemma**：谷歌为手机、笔记本等设备设计的嵌入模型。二代于 2026 年 9 月发布，把文本、图像、视频、音频放进同一个向量空间，一条查询可以同时命中文字资料和图片资料。各模态的编码器可以按需加载：只用文本时是 270M 参数，全部启用才是 740M，内存有限的设备可以只装需要的部分。一代采用 Gemma 条款，需要登录 Hugging Face 并同意使用条款后才能下载；二代改为 Apache 2.0，没有下载限制。
- **Qwen3-Embedding**：以小语言模型 Qwen3 为底座改造而成，支持在查询前加一句任务说明（例如：给定一个网页搜索查询，检索出相关段落），官方测试显示这样能把检索准确率提高 1% 到 5%。向量维度可在 32 到 1024 之间选择，存储空间紧张时可以选低维度。
- **BGE**：bge-m3 除了常规的向量检索，还能同时给出每个词的权重（作用类似传统的关键词检索）和多向量表示，三种结果一次计算全部得到。
- **Potion**：由 bge-base-en-v1.5 蒸馏而来，不经过神经网络运算，每个词直接查表得到向量再求平均。官方数据称它达到 all-MiniLM-L6-v2 约 92% 的评测成绩，速度快几个数量级，适合算力很弱的设备。

### 重排模型

重排模型要对每一篇候选各计算一次，计算量比嵌入检索大，所以通常只对召回的前几十条候选做重排。

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 上下文 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [BGE Reranker](https://huggingface.co/collections/BAAI/bge) | 智源 | base 278M，large 560M，v2-m3 568M；v2-gemma 2.5B，v2-minicpm 2.7B | base 与 large 为 MIT，v2 系列为 Apache 2.0 | base 与 large 512 token；v2-m3 与 v2-gemma 8K token；v2-minicpm 2K token | v2-m3 月下载量居首，支持多语言 |
| [Qwen3-Reranker](https://huggingface.co/collections/Qwen/qwen3-reranker) | 阿里，2025 年 6 月 | 0.6B（另有 4B、8B） | Apache 2.0 | 32K token | 支持指令，与 Qwen3-Embedding 配套使用 |
| [GTE Reranker](https://huggingface.co/collections/Alibaba-NLP/gte-models) | 阿里达摩院 | modernbert-base 150M，multilingual-base 306M | Apache 2.0 | 8K token | 前者仅支持英文，后者支持 70 多种语言 |
| [Qwen3-VL-Reranker](https://huggingface.co/collections/Qwen/qwen3-vl-reranker) | 阿里，2026 年 1 月 | 2B（另有 8B） | Apache 2.0 | 32K token | 多模态重排，查询和文档都可以包含图片、视频 |
| [Jina Reranker](https://huggingface.co/jinaai) | Jina AI | v2 278M，v3.5 597M | CC-BY-NC-4.0，非商用 | v2 1K token；v3.5 128K token | v3.5 以 Qwen3-0.6B 为底座 |
| [Multilingual Reranker](https://huggingface.co/Horizon-Labs/multilingual-reranker-small) | Horizon Labs，2026 年 10 月 | small 141M | Apache 2.0 | 8K token | 支持 40 多种语言 |

### 文本分类与判断模型

| 模型家族 | 核心功能 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [distilbert-sst-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) | 英文情感二分类 | 2022 年 3 月 | 67M | Apache 2.0 | 月下载约 324 万次 |
| [distilbert-sentiments](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student) | 多语言情感三分类 | 2023 年 5 月 | 135M | Apache 2.0 | 蒸馏出的学生模型，月下载约 108 万次 |
| [bert-sentiment](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) | 评论打一到五星 | 2022 年 3 月 | 167M | MIT | 支持多语言 |
| [FinBERT](https://huggingface.co/ProsusAI/finbert) | 金融文本情感 | 2022 年 3 月 | 109M | CC-BY-NC-SA 4.0 | 月下载约 332 万次，非商业 |
| [deberta-prompt-injection](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) | 判断输入里是否藏有提示注入攻击 | 2024 年 4 月 | 184M | Apache 2.0 | 月下载约 37 万次 |
| [phishing-email-detection](https://huggingface.co/cybersectony/phishing-email-detection-distilbert_v2.4.1) | 检测钓鱼邮件 | 2024 年 10 月 | 67M | Apache 2.0 | 月下载约 31 万次 |
| [turn-detector](https://huggingface.co/livekit/turn-detector) | 判断用户一句话是否说完 | LiveKit，2024 年 12 月 | 135M | LiveKit 模型许可 | 语音助手的关键部件，月下载约 88 万次 |
| [GlotLID](https://huggingface.co/cis-lmu/glotlid) | 判断文本属于哪种语言 | 2023 年 10 月 | 未标注参数量 | Apache 2.0 加声明条款 | 月下载约 41 万次 |
| [fasttext](https://huggingface.co/facebook/fasttext-language-identification) | 语言识别 | Meta，2023 年 3 月 | 未标注参数量 | CC-BY-NC 4.0 | 覆盖 176 种语言，非商业 |
| [roberta-mnli](https://huggingface.co/FacebookAI/roberta-large-mnli) | 零样本分类，用文字描述候选类别即可 | — | 355M | MIT | 底座为 roberta-large |

内容护栏是生成形态的判断模型，[Llama-Guard-3-1B](https://huggingface.co/meta-llama/Llama-Guard-3-1B)（Meta，2024 年 9 月）1.5B，llama3.2 许可，需人工审批，月下载约 17 万次；[ShieldGemma 2B](https://huggingface.co/google/shieldgemma-2b)（Google，2024 年 7 月）2.6B，gemma 条款，需人工审批。二者把输入和输出内容按安全类别做判断，替平台把关。

### 序列标注模型

| 模型家族 | 核心功能 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [bert-NER](https://huggingface.co/dslim/bert-base-NER) | 识别人名、机构、地名等实体 | 2022 年 3 月 | 109M | MIT | 英文模型，月下载约 102 万次 |
| [wikineural](https://huggingface.co/Babelscape/wikineural-multilingual-ner) | 多语言实体标注 | 2022 年 4 月 | 177M | CC-BY-NC-SA 4.0 | 月下载约 45 万次 |
| [bert-chinese-ner](https://huggingface.co/ckiplab/bert-base-chinese-ner) | 中文实体标注 | 台湾中研院，2022 年 3 月 | 未标注参数量 | GPL-3.0 | 月下载约 3 万次 |
| [stanford-deidentifier](https://huggingface.co/StanfordAIMI/stanford-deidentifier-base) | 找出病历中的姓名、日期等敏感信息 | 2022 年 6 月 | 未标注参数量 | MIT | 月下载约 148 万次 |
| [deid_roberta](https://huggingface.co/obi/deid_roberta_i2b2) | 医疗文本去标识 | 2022 年 3 月 | 355M | MIT | — |
| [fullstop-punctuation](https://huggingface.co/oliverguhr/fullstop-punctuation-multilang-large) | 给语音转写文本补标点 | 2022 年 3 月 | 559M | MIT | 多语言，月下载约 67 万次 |
| [punctuate-all](https://huggingface.co/kredor/punctuate-all) | 为小语种转写文本补标点 | 2022 年 4 月 | 未标注参数量 | MIT | 月下载约 64 万次 |
| [llmlingua-2](https://huggingface.co/microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank) | 标记可以删掉的词来压缩提示词 | Microsoft，2024 年 3 月 | 177M | Apache 2.0 | 月下载约 80 万次 |

### 嵌入和重排模型发展趋势

1. 以语言模型为底座：Qwen3-Embedding、EmbeddingGemma、代码检索模型 bge-code-v1 等新一代模型都由小语言模型改造而来，上下文更长，并支持指令和更多的语言。2022 至 2023 年的模型多基于 BERT 结构，一般只能处理 512 token。
2. 多模态嵌入出现：EmbeddingGemma 2、Qwen3-VL-Embedding、Jina Embeddings v5 让图片、视频与文字进入同一个向量空间，检索对象从文字扩展到多媒体资料。
3. 老型号仍是使用主流：下载量靠前的仍是 2022 至 2024 年发布的型号，all-MiniLM-L6-v2 月下载约 1.5 亿次，bge-m3 约 3700 万次；2025 年后发布的型号中下载量较高的也只有几百万次。新型号的评测分数更高，例如官方公布的数据里，Qwen3-Embedding-0.6B 在公开评测榜单 MTEB 的多语言测试中得 64.33 分，高于老型号 multilingual-e5-large-instruct 的 63.22 分，但生态切换需要时间。
4. 文件格式丰富：许多官方仓库直接附带 ONNX 格式，EmbeddingGemma、Qwen3-Embedding、Nomic Embed 另有 GGUF 格式；谷歌还为 EmbeddingGemma 2 按芯片型号（如高通 SM8650、联发科 MT6993）分别提供 LiteRT 格式文件，供手机芯片加速使用。
5. 判断类小模型下载量大，非商业条款也多：SST-2 情感模型月下载约 324 万次，FinBERT 约 332 万次；FinBERT、fastText 语言识别和 wikineural 都是 CC 系非商业条款。安全场景在 2024 年后催生了一批新模型，提示注入检测、钓鱼邮件检测和内容护栏都在其后出现；护栏模型都要求人工审批，并采用各家自有许可。

## 3. 语音模型

语音模型处理的是声音，按任务分为以下几类：

- 语音识别：把人说的话转成文字。
- 语音合成：把文字读出来。
- 语音活动检测：判断一段声音里有没有人在说话，模型很小。
- 关键词唤醒：一直监听麦克风，听到指定的词就触发。
- 声音分类：判断声音里是什么事件、哪种语言、什么情绪。
- 说话人识别与分离：判断是谁在说话，以及录音里每句话分别是谁说的。
- 语音降噪：把录音里的噪声压掉。

前四类通常配合使用，设备先用关键词唤醒和活动检测守着麦克风，有人说话才启动识别，识别出的文字交给应用处理，需要回应时再由合成读出来。

### 语音识别

识别分流式和非流式两种。流式边说边出字，适合实时对话；非流式要等一段话说完才给出结果。

下表是通用和多语言的模型家族：

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 语言 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Whisper](https://huggingface.co/collections/openai/whisper-release) | OpenAI | tiny 38M、base 73M、small 242M、medium 764M、large-v3 1.5B、large-v3-turbo 809M | Apache 2.0，turbo 版为 MIT | 99 种语言，含中文 | 使用最广的识别模型，衍生版本很多 |
| [WAV2Vec 2.0](https://huggingface.co/facebook/wav2vec2-large-xlsr-53) 与 [MMS](https://huggingface.co/facebook/mms-1b-all) | Meta | base 94M、large-xlsr-53 317M；MMS 1B | Apache 2.0，MMS 为 CC-BY-NC-4.0（非商用） | 53 种语言；MMS 为 1162 种 | 要针对具体语言微调后才能使用，社区有大量单语言微调版 |
| [Parakeet](https://huggingface.co/collections/nvidia/parakeet-asr) 与 [Canary](https://huggingface.co/nvidia/canary-1b-v2) | NVIDIA | parakeet 110M、0.6B；canary 1B | CC-BY-4.0 | 英文，或 25 种欧洲语言 | 速度快，不支持中文；Canary 还能把语音翻译成其他语言 |
| [Nemotron ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | NVIDIA，2026 年 5 月 | 0.6B | OpenMDW 1.1 | 40 个语种与地区变体，含普通话 | 原生流式识别，延迟和准确率可以在运行时调整 |
| [Granite Speech](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | IBM，2026 年 8 月 | 470M | Apache 2.0 | 7 种语言，不含中文 | 速度很快，面向笔记本和手机 |
| [Moonshine](https://huggingface.co/moonshine-ai) | Useful Sensors | tiny 27M、base 61M；流式版 34M、123M、245M | MIT | 仅英文 | 为内存和算力受限的设备设计，2026 年 1 月推出流式版 |
| [VibeVoice-ASR](https://huggingface.co/collections/microsoft/vibevoice) | 微软，2026 年 9 月 | 流式版 1.5B | MIT | 10 种语言，含中文 | 流式识别，同时标出说话人，支持热词（指定优先识别的词） |
| [Voxtral Mini Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Mistral，2026 年 1 月 | 4B | Apache 2.0 | 13 种语言，含中文 | 原生流式识别，延迟可在 240 毫秒到 2.4 秒之间调整，面向设备端部署 |

下表是以中文和方言见长的模型家族：

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 语言 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Qwen3-ASR](https://huggingface.co/collections/Qwen/qwen3-asr) | 阿里，2026 年 1 月 | 0.6B、1.7B | Apache 2.0 | 30 种语言与 22 种中文方言 | 同一系列还有一个给文字打时间戳的对齐模型 |
| [FunASR 系列](https://huggingface.co/FunAudioLLM) | 阿里 | [Paraformer](https://huggingface.co/funasr/paraformer-zh) 220M、[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) 约 234M、[Fun-ASR-Nano](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) 0.8B | SenseVoice 为自定义许可，其余为 Apache 2.0 | 以中文和英文为主，Fun-ASR-Nano 另支持日语和 7 种中文方言 | 中文场景常用；SenseVoice 还能识别情绪和掌声、音乐等声音事件 |
| [FireRedASR2](https://huggingface.co/collections/FireRedTeam/fireredasr2s) | 小红书，2026 年 2 月 | AED 版权重约 4.7 GB，LLM 版约 3.6 GB | Apache 2.0 | 普通话、多种中文方言与口音、英文 | 有 AED 和 LLM 两个版本，LLM 版准确率更高；支持中英混说，也能识别唱歌 |
| [GLM-ASR-Nano](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) | 智谱，2025 年 12 月 | 1.5B | MIT | 中文、英文 | 粤语等方言的识别能力强 |

补充说明：

- **Whisper**：同一个模型有四种常见形态，按设备选就行。[faster-whisper](https://huggingface.co/Systran) 用 CTranslate2 重新打包，速度快；[whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) 用 ggml 自己的 .bin 格式，只用 CPU 也能运行，并支持苹果的 Metal 与 Core ML、Vulkan、NVIDIA 与 AMD 的 GPU，以及 Ryzen AI、昇腾等 NPU 加速；[WhisperKit](https://huggingface.co/argmaxinc/whisperkit-coreml) 是 CoreML 格式，面向苹果设备；[distil-whisper](https://huggingface.co/distil-whisper/distil-large-v3) 是蒸馏版，只有英文，更小更快。
- **SenseVoiceSmall**：速度很快，官方数据是处理 10 秒音频只需 70 毫秒，比 Whisper-large 快 15 倍。它使用 FunASR 自己的模型许可，商用前要读一下条款。
- **Qwen3-ASR**：流式识别目前只有 vLLM 一种后端支持。vLLM 主要面向带 GPU 的服务器，所以流式用法更适合放在有 GPU 的节点上，设备端可以用非流式。

### 语音合成

合成模型里常见的声音克隆，指用几秒钟的录音复刻出一个人的音色。

下表是通用和多语言的模型家族：

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 语言 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | Hexgrad | 82M | Apache 2.0 | 英文为主，另有中文、日文等共 8 种语言；[中文版](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)含 100 个中文音色 | 月下载量居首，速度快、成本低 |
| [Piper](https://huggingface.co/rhasspy/piper-voices) | Rhasspy | 单个音色文件约 20 MB 至 115 MB | 音色的许可证随各自的训练数据集而定 | 35 种语言，含中文 | ONNX 格式，被读屏软件 NVDA 等项目采用 |
| [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) | 阿里，2026 年 1 月 | 0.6B、1.7B | Apache 2.0 | 10 种语言 | 分 Base、CustomVoice、VoiceDesign 三种型号，都支持流式输出 |
| [CosyVoice](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | 阿里，2025 年 12 月 | 0.5B，初代为 300M | Apache 2.0 | 9 种语言与 18 种以上中文方言 | 支持声音克隆，也能用文字指令控制语气和语速 |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | OpenBMB，2026 年 4 月 | 2B | Apache 2.0 | 30 种语言与 9 种中文方言 | 支持声音克隆，也能按文字描述设计音色 |
| [MeloTTS](https://huggingface.co/myshell-ai) | MyShell | 权重文件约 200 MB | MIT | 中、英、日、韩、西、法 | 在 CPU 上可以实时合成 |
| [VibeVoice](https://huggingface.co/collections/microsoft/vibevoice) | 微软，2025 年 8 月 | 0.5B（实时版）、1.5B | MIT，1.5B 版的模型卡注明限于研究用途 | 中、英；实时版以英文为主 | 能合成最长 90 分钟、最多 4 个说话人的音频 |
| [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) | Resemble AI | 0.5B | MIT | 23 种语言，含中文 | 支持声音克隆，可以调节情绪强度 |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | k2-fsa，2026 年 3 月 | 0.6B | 代码为 Apache 2.0，模型为 CC-BY-NC（非商用） | 600 多种语言 | 支持声音克隆，也能按性别、年龄等属性设计音色 |

下表是专门做小的模型家族，不需要 GPU 就能运行：

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 语言 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) | 复旦 MOSS，2026 年 4 月 | 0.1B | Apache 2.0 | 20 种语言，含中文 | 4 核 CPU 上可以流式合成 |
| [KittenTTS](https://huggingface.co/KittenML) | Stellon Labs | nano 15M；2 代 1.7B | nano 为 Apache 2.0；2 代为社区许可，商用需向厂商登记 | nano 仅英文；2 代 16 种语言，含中文 | nano 不需要 GPU，模型文件约 50 MB |
| [Phonon](https://huggingface.co/collections/gradium/phonon) | Gradium，2026 年 10 月 | 31M、40M | 31m-en 为 Apache 2.0，其余为 CC-BY-NC-4.0（非商用） | 英、法、德、西、葡 | 能在浏览器和手机的 CPU 上运行 |
| [Pocket TTS](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) | Kyutai，2026 年 1 月 | 0.1B | CC-BY-4.0 | 英、法、德、葡、意、西 | 只用 CPU，合成速度比播放速度快 |

声音克隆类模型采用非商用许可的不少，[F5-TTS](https://huggingface.co/SWivid/F5-TTS)、[XTTS v2](https://huggingface.co/coqui/XTTS-v2)、[Voxtral TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603)、[Spark-TTS](https://huggingface.co/SparkAudio/Spark-TTS-0.5B) 是 CC-BY-NC 系列许可，[Fish Audio](https://huggingface.co/fishaudio/s2-pro) 仅限研究，[IndexTTS](https://huggingface.co/IndexTeam/IndexTTS-2.5) 使用 B 站自有的许可协议。商用产品选用时要逐个核对。

### 语音活动检测

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Silero | 模型约 2 MB | MIT | 使用最广；有 ONNX 和 PyTorch 两种格式，单核处理 30 毫秒音频不到 1 毫秒 |
| [FSMN-VAD](https://huggingface.co/funasr/fsmn-vad) | 阿里 FunASR | 模型约 1.7 MB | Apache 2.0 | 支持流式和非流式 |
| [TEN VAD](https://github.com/TEN-framework/ten-vad) | TEN Framework，2025 年 | 库文件约 0.5 MB | Apache 2.0 | 官方数据称精度和计算量都优于 Silero VAD，已集成进 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) |
| [FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD) | 小红书，2026 年 2 月 | 0.6M | Apache 2.0 | 能区分说话、唱歌和音乐三种声音 |
| [pyannote segmentation](https://huggingface.co/pyannote/segmentation-3.0) | pyannote | 模型约 6 MB | MIT，需登录并同意条款 | 用于说话人分离，判断每段话是谁说的 |

### 关键词唤醒

| 模型家族 | 维护方 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [openWakeWord](https://github.com/dscripka/openWakeWord) | — | 每个唤醒词的模型约 0.85 MB | 代码为 Apache 2.0，自带的预训练模型为 CC-BY-NC-SA 4.0（非商用） | 自带常见英文唤醒词；树莓派 3 的单核可以同时运行 15 到 20 个模型 |
| [microWakeWord](https://github.com/kahrendt/microWakeWord) | — | 每个模型约 60 KB 至 115 KB | Apache 2.0，模型权重也在许可范围内 | 为微控制器等低功耗设备设计，自带少量现成唤醒词，也可以自己训练 |
| [Zipformer 关键词模型](https://k2-fsa.github.io/sherpa/onnx/kws/index.html) | k2-fsa | 约 3M | Apache 2.0 | 有中英混合模型；关键词用文本列出即可，不用重新训练 |
| [Porcupine](https://github.com/Picovoice/porcupine) | Picovoice | 未公开 | SDK 源码为 Apache 2.0，使用时需在厂商控制台注册 | 商业产品，内置唤醒词免费，自定义唤醒词在控制台训练 |

### 声音分类

声音分类模型判断声音里是什么，属于哪种声音事件、哪种语言、什么情绪，或者说话人大致的年龄与性别。标注了参数量的型号在 87M 到 967M 之间，多数在 2 亿以内，CPU 就能推理。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [音频事件分类](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | MIT，2022 年 11 月 | 87M | BSD-3 | AudioSet 527 类声音事件，月下载约 152 万次 |
| [音频-文本联合嵌入](https://huggingface.co/laion/clap-htsat-fused) | Laion，2023 年 2 月 | 154M | Apache 2.0 | 用文字检索或判断音频内容，月下载约 766 万次 |
| [年龄与性别识别](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) | 2023 年 9 月 | 318M | CC-BY-NC-SA 4.0 | 从声音判断说话人，月下载约 248 万次 |
| [语音情感](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) | 2022 年 4 月 | 165M | CC-BY-NC-SA 4.0 | 唤醒度与效价两个维度打分 |
| [语言识别（107 种）](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | SpeechBrain，2022 年 3 月 | 未标注参数量 | Apache 2.0 | ECAPA-TDNN 结构，月下载约 10 万次 |
| [语言识别（1024 种）](https://huggingface.co/facebook/mms-lid-1024) | Meta，2023 年 6 月 | 967M | CC-BY-NC 4.0 | 月下载约 12 万次 |

### 说话人识别与分离

这类模型回答是谁在说话。验证模型比对两段声音是否出自同一人，分离模型判断录音里每句话分别是谁说的。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [说话人验证](https://huggingface.co/nvidia/speakerverification_en_titanet_large) | NVIDIA，2022 年 7 月 | 未标注参数量 | CC-BY 4.0 | 声纹嵌入，比对两段声音是否同一人，月下载约 7 万次 |
| [说话人分离](https://huggingface.co/pyannote/speaker-diarization-3.1) | Hugging Face，2023 年 11 月 | 流水线 | MIT，登记后下载 | 判断每句话是谁说的，月下载约 564 万次 |
| [说话人分离（新版）](https://huggingface.co/pyannote/speaker-diarization-community-1) | 2025 年 4 月 | 流水线 | CC-BY 4.0，登记后下载 | 月下载约 476 万次 |
| [说话人分离（Nemotron）](https://huggingface.co/nvidia/Nemotron-3-Diarization) | NVIDIA，2026 年 9 月 | 99M | OpenMDW 1.1 | 另有社区转出的 GGUF 版本，月下载约 22 万次 |

### 语音降噪

语音降噪把录音里的噪声压掉，这类模型以轻量方案为主。[RNNoise](https://github.com/xiph/rnnoise)（Xiph，BSD-3）是循环网络降噪库，直接以 C 代码库的形式发布；[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)（GitHub）采用 MIT 与 Apache 2.0 双许可，社区提供了 ONNX 与 CoreML 转换。

### 语音模型发展趋势

1. 以语言模型为底座，并支持流式：新一代模型多以小语言模型为底座，例如 OmniVoice 基于 Qwen3-0.6B，VibeVoice 基于 Qwen2.5。新出的识别模型普遍原生支持流式识别，合成模型也普遍支持流式输出。
2. 中文方言成为国产模型的竞争点：识别侧 Qwen3-ASR 覆盖 22 种方言，FireRedASR2、GLM-ASR-Nano、Fun-ASR-Nano 都把方言和口音作为重点；合成侧 CosyVoice 支持 18 种以上方言。
3. 超小模型不断出现：34M 的 Moonshine 流式版、0.1B 的 MOSS-TTS-Nano 和 Pocket TTS、31M 的 Phonon、15M 的 KittenTTS，以及 0.6M 的 FireRedVAD，这些模型不需要 GPU 就能运行。
4. 许可证要分层看：代码、模型权重、音色可能是三种不同的许可。OmniVoice 的代码是 Apache 2.0，模型却是非商用；openWakeWord 的代码开源，自带的预训练模型是非商用；Piper 各个音色的许可随训练数据集而不同。语音领域还有 CC-BY-4.0、OpenMDW 1.1 等许可类型，商用前要读模型卡原文。
5. 声音内容的识别模型下载量大，非商业条款也多：CLAP 月下载约 766 万次，pyannote 说话人分离 3.1 约 564 万次；audeering 的年龄性别识别与语音情感模型、MMS 的语种识别都是 CC 系非商业。说话人分离也有了 GGUF 版本，GGUF 格式扩展到了这类任务。

## 4. 视觉与多模态模型

视觉模型处理的是图片和视频，按任务分为以下几类：

- 视觉语言模型：输入图片、视频或文字，用文字回答问题、描述内容。
- 文档识别模型：把图片里的文字、表格、公式转成可编辑的文本，也叫 OCR。
- 目标检测模型：找出图里有哪些物体，用方框标出位置。
- 图像分类与特征提取模型：判断图片属于哪一类，或把图片转换成向量。
- 分割、深度与人体姿态模型：划分图像区域、推算画面远近、找出人体和面部的关键点。
- 图像生成模型：按文字描述生成图片。
- 图像与视频的增强与修复模型：放大图像、补全缺失区域、修复人脸、补出中间帧提高视频帧率。
- 视频理解模型：识别视频里的动作或类别，或提取视频特征。

视觉语言模型由视觉编码器和语言模型两部分组成，前者把图片转成模型能处理的数字序列。档位名称里的数字通常只标语言模型的参数量，加上视觉编码器后总数略高，例如 Qwen3-VL-4B 共 4.4B。GGUF 和 ONNX 是两种常见的模型文件格式，分别供 llama.cpp 和 ONNX Runtime 这类推理引擎加载。

### 视觉语言模型

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [Qwen3-VL](https://huggingface.co/collections/Qwen/qwen3-vl) | 阿里，2025 年 10 月 | 2B、4B（另有 8B 及以上） | Apache 2.0 | 支持视频理解和文字识别，识别覆盖 32 种语言；能看懂手机和电脑的界面截图；上下文 256K，可扩展至 1M |
| [Qwen2.5-VL](https://huggingface.co/collections/Qwen/qwen25-vl) 与 [Qwen2-VL](https://huggingface.co/collections/Qwen/qwen2-vl) | 阿里，2024 年 8 月、2025 年 1 月 | 2.5-VL 3B；2-VL 2B | 2.5-VL 的 3B 档为 Qwen Research 许可，仅限研究；2-VL 2B 为 Apache 2.0 | 上一代模型。3B 档月下载约 177 万次，仍高于 Qwen3-VL 的 4B 档（约 139 万次） |
| [Qwen3.5 Small](https://huggingface.co/collections/Qwen/qwen35) | 阿里，2026 年 3 月 | 0.8B、2B、4B | Apache 2.0 | 原生多模态，支持 201 种语言与方言；官方数据显示视觉理解成绩超过 Qwen3-VL |
| [Gemma 3](https://huggingface.co/collections/google/gemma-3-release) | 谷歌，2025 年 3 月 | 4B | Gemma 条款 | 4B 档可输入图片，支持 140 多种语言，上下文 128K；下载需提交申请，由人工审批 |
| [Gemma 4](https://huggingface.co/collections/google/gemma-4) | 谷歌，2026 年 | E2B、E4B | Apache 2.0 | 支持文字、图片、音频输入；小档还可以输入带声音的视频 |
| [PaliGemma 2](https://huggingface.co/collections/google/paligemma-2-release) | 谷歌，2024 年 | 3B（另有 10B、28B） | Gemma 条款 | 轻量图文模型，可做图片描述、看图问答、读字、物体检测和分割；下载需提交申请 |
| [Florence-2](https://huggingface.co/collections/microsoft/florence) | 微软，2024 年 6 月 | base 0.23B、large 0.77B | MIT | 用文字提示切换任务，覆盖图片描述、物体检测、区域描述、文字识别；base 档月下载约 1957 万次，是视觉语言模型里下载最多的 |
| [SmolVLM](https://huggingface.co/collections/HuggingFaceTB/smolvlm) 与 [SmolVLM2](https://huggingface.co/collections/HuggingFaceTB/smolvlm2-smallest-video-lm-ever) | Hugging Face，2025 年 1 月、2 月 | 256M、500M、2.2B | Apache 2.0 | 轻量级，以英文为主；二代支持视频输入；256M 和 500M 档附带 ONNX 文件 |
| [Moondream 2](https://huggingface.co/vikhyatk/moondream2) | 2024 年 3 月 | 1.9B | Apache 2.0 | 图片描述、看图问答、指出图中物体的位置；新一代 Moondream 3 预览版为 9.3B，超出本文范围 |
| [InternVL](https://huggingface.co/collections/OpenGVLab/internvl3) | 上海人工智能实验室 | 3 代 1B、2B；[3.5 代](https://huggingface.co/collections/OpenGVLab/internvl35) 4B | Apache 2.0 | 支持调用工具、操作图形界面、工业图像分析 |
| [MiniCPM-V](https://huggingface.co/collections/openbmb/minicpm-v-46) | 面壁智能 | 4.6 版 1.3B（2026 年 4 月）；[4.7 版](https://huggingface.co/collections/openbmb/minicpm-v-47) 1B（2026 年 10 月） | Apache 2.0 | 面向边缘部署，支持 llama.cpp 和 Ollama；4.7 版可在手机上运行 |
| [Granite Vision](https://huggingface.co/collections/ibm-granite/granite-vision) | IBM，2025 年 6 月至 2026 年 10 月 | 3.3 版 2B；4.1 版、5.0 版 4B | Apache 2.0 | 专做文档理解，能从图表里提取出数据；3.3 和 4.1 版仅支持英文，5.0 版支持 12 种语言的图表和中文、日文表格 |
| [LFM2.5-VL](https://huggingface.co/collections/LiquidAI/lfm25-vl) 与 [LFM3-VL](https://huggingface.co/collections/LiquidAI/lfm3) | Liquid AI，2026 年 1 月至 10 月 | 450M、1.6B、3B；LFM3-VL 2B | LFM Open License v1.0 | 为端侧设计；3B 档和 LFM3-VL 支持 16 种语言，含中文；提供 GGUF 和 ONNX 版本 |
| [Molmo2](https://huggingface.co/collections/allenai/molmo2) | Allen AI，2025 年 12 月 | 4B | Apache 2.0 | 支持图片和视频理解，能指出物体在视频中的位置；以英文为主 |
| [MedGemma](https://huggingface.co/collections/google/medgemma-release) | 谷歌，2025 年 5 月至 2026 年 12 月 | 4B；[二代](https://huggingface.co/collections/google/medgemma-2) E4B | Health AI Developer Foundations 条款 | 医疗专用，能读胸片、皮肤、眼底、病理切片等影像；下载需同意使用条款 |

补充说明：

- **Qwen3-VL**：定位不限于看图问答。它能识别手机和电脑的界面截图，理解每个元素的作用，进而调用工具完成操作；上下文可以扩展到 1M token，能装下数小时的视频。
- **SmolVLM2**：官方用 500M 档做了完全在手机本地运行的应用演示。256M 和 500M 档的仓库附带 ONNX 文件，算力弱的设备也有可用的版本。
- **MiniCPM-V**：面壁智能面向端侧的系列。4.6 版由 SigLIP2 视觉编码器和 Qwen3.5-0.8B 语言模型组成，官方称是最适合边缘部署的一代；4.7 版可以部署到 iOS、安卓和鸿蒙手机，发布时就适配了瑞芯微、英特尔、AMD、Arm 等芯片平台。
- **Florence-2**：base 档只有 2.3 亿参数，靠提示词切换任务，例如 `<CAPTION>` 生成描述、`<OD>` 检测物体、`<OCR>` 识别文字，一个模型覆盖多项任务。
- **MedGemma**：谷歌面向医疗的专用模型，在脱敏的医疗数据上训练，覆盖胸片、皮肤、眼底、病理切片等影像。它使用谷歌健康 AI 专用的使用条款，商用前要单独阅读。

### 文档识别模型

文档识别俗称 OCR（Optical Character Recognition，光学字符识别），指把图片里的文字转成可编辑文本的技术。早期的 OCR 只认文字本身，现在的任务扩展到了整页解析，要把表格、公式和版面结构一起还原出来。技术上有两条路线。传统路线把任务拆成两步，先用检测模型找出文字在图中的位置，再用识别模型把每一行认出来，每一步的模型都很小。端到端路线用一个模型直接把整页转成文本，下表的多数模型属于这一类。

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [PP-OCR](https://huggingface.co/collections/PaddlePaddle/pp-ocrv6) | 百度飞桨 | v6 系列 1.5M 至 34.5M，其中识别模型最大 19M；tiny 档检测模型 1.7 MB、识别模型 4.3 MB | Apache 2.0 | 传统路线，检测和识别各用一个小模型；v6 于 2026 年 6 月发布，支持 50 种语言 |
| [DeepSeek-OCR](https://huggingface.co/collections/deepseek-ai/deepseek-ocr) | 深度求索，2025 年 10 月 | 3.3B；[二代](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) 3.4B（2026 年 1 月） | 一代为 MIT，二代为 Apache 2.0 | 把一页文档压缩成 64 到 400 个视觉 token，以减少计算量；一代月下载约 195 万次 |
| [PaddleOCR-VL](https://huggingface.co/collections/PaddlePaddle/paddleocr-vl) | 百度飞桨，2025 年 10 月 | 0.9B | Apache 2.0 | 识别模型 0.9B，配合独立的版面分析模型；支持 109 种语言 |
| [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | 智谱，2026 年 1 月 | 1.3B，其中语言模型 0.9B | MIT | 面向复杂文档，支持 vLLM、SGLang 和 Ollama 部署；月下载约 248 万次 |
| [HunyuanOCR](https://huggingface.co/tencent/HunyuanOCR) | 腾讯，2025 年 11 月 | 1.1B（1.5 版） | 腾讯混元社区许可 | 文档解析、图中文字定位、信息抽取、图文翻译四个任务合一；1.5 版于 2026 年 7 月发布，可在笔记本电脑上用 llama.cpp 运行 |
| [Unlimited-OCR](https://huggingface.co/collections/baidu/unlimited-ocr) | 百度，2026 年 6 月 | 3.3B；[二代](https://huggingface.co/baidu/Unlimited-OCR-2) 3.3B（2026 年 10 月） | MIT | 在 DeepSeek-OCR 的基础上改进，二代支持不限页数的多页解析；一代月下载约 472 万次，是这类模型里下载最多的 |
| [Nemotron Parse](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0) | NVIDIA，2026 年 6 月 | 2.0 版 0.9B；[3.5 版](https://huggingface.co/nvidia/Nemotron-3.5-Parse) 0.6B（2026 年 9 月） | OpenMDW 1.1 | 输出文字、版面类别、位置框和阅读顺序；3.5 版在 163 个语言与文字条目上做了评测 |
| [Granite Docling](https://huggingface.co/collections/ibm-granite/granite-docling) | IBM，2025 年 5 月至 2026 年 11 月 | 258M；[二代](https://huggingface.co/ibm-granite/granite-docling-v2-500m) 500M、2B | Apache 2.0 | 把整页转成 Markdown、HTML 或 JSON；258M 版仅支持英文，二代加强了中文、日文、韩文和混排页面 |
| [LightOnOCR-2](https://huggingface.co/collections/lightonai/lightonocr-2) | LightOn，2026 年 1 月 | 1B | Apache 2.0 | 端到端把文档转成文本，能处理表格、收据、表单和多栏版式 |
| [dots.ocr](https://huggingface.co/collections/dots-studio/dotsocr) | dots studio，2025 年 7 月 | 3B | MIT | 语言模型部分 1.7B；一个模型同时完成版面检测和内容识别，并保持阅读顺序 |
| [OvisOCR3](https://huggingface.co/collections/ATH-MaaS/ovisocr3) | 2026 年 10 月 | 0.8B | Apache 2.0 | 以 Qwen3.5-0.8B 为底座，集文档解析、通用文字识别、信息抽取于一体 |
| [GOT-OCR 2.0](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf) | 阶跃星辰，2024 年 11 月 | 560M | Apache 2.0 | 较早的端到端模型，支持文档、场景文字、表格、图表、公式，可一次处理多页 |

更早的 OCR 引擎 [Tesseract](https://github.com/tesseract-ocr/tesseract) 由惠普在 1985 年至 1994 年间开发，2005 年开源，代码为 Apache 2.0。它的第 4 版加入了基于 LSTM 网络的识别引擎，英文快速版模型只有 4 MB。

补充说明：

- **PP-OCR**：传统路线的代表。tiny 档的检测模型 1.7 MB、识别模型 4.3 MB，合计不到 10 MB。v6 的识别模型做到 19M 参数，官方数据显示识别准确率超过了上一代的 server 档。
- **DeepSeek-OCR**：思路是用少量视觉 token 表示一页文档。token 是模型处理信息的最小单位，一张图会被切成若干个 token。按官方说明，512×512 的小图只用 64 个视觉 token，1280×1280 的大图用 400 个，计算量随之下降。
- **Unlimited-OCR**：二代针对多页文档，把图文注意力的计算量限制在固定大小，官方称可以在有限的上下文窗口里解析不限页数的文档。
- **HunyuanOCR**：1.5 版用投机解码加快出字速度，即先由小模型猜出一段、再由大模型校对；同时提供了 GGUF 版本，可以在笔记本电脑上用 llama.cpp 运行。

### 目标检测模型

YOLO 系列是最流行的实时检测框架，同一套工具还覆盖分割、分类、姿态估计等任务。开放词汇指要检测的类别不限于训练时见过的那些，可以由输入的文字临时指定。

| 模型家族 | 维护方 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [YOLO](https://docs.ultralytics.com/models) | Ultralytics | YOLO26 五档：n 2.4M、s 9.5M、m 20.4M、l 24.8M、x 55.7M | AGPL-3.0，或向厂商购买企业许可 | YOLO26 可以省去除重复方框的后处理（非极大值抑制）；官方称 n 档在 CPU 上比 YOLO11n 快 43% |
| [RT-DETR](https://github.com/lyuwenyu/RT-DETR) | 百度 | R50 版 43M、R101 版 77M | Apache 2.0 | 端到端的实时检测 Transformer，输出不需要非极大值抑制；2025 年 11 月更新到 v4 |
| [D-FINE](https://github.com/Peterande/D-FINE) | 中国科学技术大学团队 | N 4M、S 10M、M 19M、L 31M、X 62M | Apache 2.0 | 以定位精度见长的实时检测器；用 Objects365 预训练的权重受数据集条款约束，商用前要核对 |
| [RF-DETR](https://github.com/roboflow/rf-detr) | Roboflow | Nano 30.5M、Small 32.1M、Medium 33.7M、Large 33.9M | Apache 2.0 | 四档参数量接近，靠输入分辨率区分；XL 及以上为另一套许可 |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) | IDEA 研究院 | tiny 172M、base 233M | Apache 2.0 | 开放词汇检测，用一句话描述要找的物体 |
| [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) | 谷歌 | base 155M、large 438M | Apache 2.0 | 开放词汇检测，用文字描述要找的物体 |

### 图像分类与特征提取模型

分类模型判断一张图属于哪个类别。第一张表里的型号多为骨干网络，即其他视觉模型复用的基础网络。它们在通用图片数据集 ImageNet 上训练，实际使用时通常换成自己的数据再训练一遍。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [MobileNet](https://huggingface.co/collections/timm/mobilenetv4-pretrained-weights) | 谷歌 | V3-Small 2.5M、V3-Large 5.5M、V4-Conv-Small 3.8M、V4-Conv-Medium 9.7M | Apache 2.0 | 为手机等移动设备设计的轻量网络 |
| [EfficientNet](https://huggingface.co/timm/efficientnet_b0.ra_in1k) | 谷歌 | B0 5.3M、V2-S 24M | Apache 2.0 | V2-S 档月下载约 297 万次 |
| [ResNet](https://huggingface.co/timm/resnet18.a1_in1k) | 微软研究院，2015 年 | ResNet-18 12M、ResNet-50 26M | Apache 2.0 | 经典的卷积网络；ResNet-18 月下载约 183 万次 |
| [ViT](https://huggingface.co/google/vit-base-patch16-224) | 谷歌，2020 年 | ViT-S 22M、ViT-Base 86M | Apache 2.0 | 把 Transformer 结构用在图片上的早期模型；ViT-Base 月下载约 961 万次，居分类模型首位 |
| [EfficientViT](https://huggingface.co/timm/efficientvit_b0.r224_in1k) 与 [EdgeNeXt](https://huggingface.co/timm/edgenext_small.usi_in1k) | EfficientViT 为麻省理工学院，EdgeNeXt 发布于 2022 年 | B0 3.4M；small 5.6M | Apache 2.0；EdgeNeXt 为 MIT | 面向设备的轻量骨干网络 |

第二张表的模型把图片和文字各自转换成向量，意思相近的内容得到的向量距离也近，用于按文字搜图、图片去重和相似图片检索。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) | OpenAI，2021 年 | ViT-B/32 151M | MIT | 按文字描述给图片分类，不需要额外训练；仅支持英文；月下载约 1607 万次 |
| [SigLIP 2](https://huggingface.co/collections/google/siglip2) | 谷歌，2025 年 2 月 | base 375M、so400m 1.14B | Apache 2.0 | 多语言图文编码器，也用作视觉语言模型的视觉编码器 |
| [Chinese-CLIP](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16) | 阿里达摩院，2022 年 | ViT-B/16 版 | MIT | 中文版 CLIP，用约 2 亿中文图文对训练 |
| [DINOv2](https://huggingface.co/collections/facebook/dinov2) | Meta，2023 年 | small 22M、base 87M、large 0.3B、giant 1.14B | Apache 2.0 | 不依赖人工标注、靠图片自身训练出的特征模型，输出的图片向量可用于分类、分割和检索 |
| [DINOv3](https://huggingface.co/collections/facebook/dinov3) | Meta，2025 年 8 月 | ViT-S 21M、ViT-B 86M、ViT-L 0.3B；ConvNeXt-T 28M | DINOv3 License（Meta 自有许可） | 下载需提交申请，由人工审批 |

### 分割、深度与人体姿态模型

分割给每个像素分配类别或归属，抠图把主体从背景里分离出来。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [SAM 2](https://huggingface.co/facebook/sam2.1-hiera-tiny) | Meta，2024 年 9 月 | tiny 38.9M、small 46M、base-plus 80.8M、large 224M | Apache 2.0 | 按点或方框的提示分割出物体，还能在视频里持续跟踪同一物体 |
| [SAM 3](https://huggingface.co/collections/facebook/sam3) | Meta，2025 年 11 月 | 848M | SAM License（Meta 自有许可） | 按文字描述的概念找出并分割物体，也支持给出示例图片；下载需提交申请 |
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | 2023 年 | 9.66M | MIT | 把 SAM 的图像编码器换成 5M 的 TinyViT，官方演示可在 CPU 上运行 |
| [SegFormer](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) | NVIDIA，2021 年 | b0 3.8M 等六个档位 | NVIDIA 自有许可，仅限研究用途 | 语义分割，给每个像素分配类别 |
| [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) | 2022 年 | 151M | Apache 2.0 | 用文字描述指定要分割的区域 |
| [BiRefNet](https://huggingface.co/collections/ZhengPeng7/birefnet) | 2024 年 | 220M；lite 版 44M | MIT | 高分辨率抠图；月下载约 94 万次 |
| [RMBG](https://huggingface.co/collections/briaai/rmbg) | BRIA AI | 1.4 版 44M、2.0 版 221M | BRIA 自有许可，非商用，商用需购买 | 去除背景的抠图模型 |

深度估计从单张图片推算画面里各部分的远近。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [Depth Anything V2](https://huggingface.co/collections/depth-anything/depth-anything-v2) | 2024 年 6 月 | small 25M、base 97M、large 335M | small 为 Apache 2.0；base 与 large 为 CC-BY-NC-4.0（非商用） | small 档月下载约 123 万次 |
| [Depth Anything 3](https://huggingface.co/collections/depth-anything/depth-anything-3) | 2025 年 11 月 | small 34M、base 135M、large 411M | small 与 base 为 Apache 2.0；large 为 CC-BY-NC-4.0 | 同时估计多张图片的深度和相机位姿 |
| [MiDaS](https://github.com/isl-org/MiDaS) | 英特尔，2020 年 | DPT-Hybrid 123M、DPT-SwinV2-Tiny 41M | MIT | 较早的单目深度模型 |

人体姿态模型找出人体或面部的关键点，用于动作识别、人脸检测和识别。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | OpenMMLab，2023 年 | t 3.3M、s 5.5M、m 13.6M、l 27.7M | Apache 2.0 | 估计人体关键点；官方数据称 s 档在骁龙 865 手机芯片上达到每秒 70 帧以上 |
| [YOLO 姿态模型](https://docs.ultralytics.com/tasks/pose) | Ultralytics | YOLO26n-pose 2.9M、YOLO26s-pose 10.4M | AGPL-3.0，或向厂商购买企业许可 | 与 YOLO 检测模型共用一套训练和部署工具 |
| [MediaPipe 视觉模型](https://developers.google.com/edge/mediapipe/solutions) | 谷歌 | 姿态 Heavy 模型文件 29 MB | Apache 2.0 | 一套预训练模型覆盖人体姿态、手部关键点、人脸检测与关键点、自拍分割 |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | OpenCV Zoo | 模型文件 227 KB，int8 量化版 98 KB | MIT | 轻量人脸检测，论文标题称毫秒级 |
| [InsightFace](https://github.com/deepinsight/insightface) | — | Buffalo_L 等模型包 | 代码为 MIT；预训练模型仅限非商用研究，商用需联系厂商 | 人脸检测与识别 |

### 图像生成模型

图像生成模型的计算量大。下表是参数量在 4B 以下、权重可以下载的主要型号，表中的档位只指生成网络，配套的文本编码器往往要另外加载。

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [FLUX.2 klein](https://huggingface.co/collections/black-forest-labs/flux2) | Black Forest Labs，2026 年 1 月 | 4B（另有 9B） | 4B 为 Apache 2.0；9B 为非商用许可 | 文生图、图片编辑、多图参考；官方称 4B 档需要 13GB 左右显存，面向 RTX 3090 这类消费级显卡 |
| [SANA](https://huggingface.co/collections/Efficient-Large-Model/sana) | NVIDIA，2024 年 11 月 | 0.6B（SANA 1.5 另有 1.6B） | Apache 2.0；配套的 Gemma-2-2B 文本编码器适用 Gemma 条款 | 线性扩散 Transformer；文本编码器需另外加载 |
| [PixArt-Σ](https://huggingface.co/collections/PixArt-alpha/pixart-sigma) | 2024 年 3 月 | 0.6B | CreativeML OpenRAIL++-M | 另需 T5 文本编码器 |
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | Stability AI，2022 年 8 月 | 主体网络 860M，连同文本编码器约 1.1B | CreativeML OpenRAIL-M | 发布时间早，社区在它之上训练了许多微调模型，有的微调版月下载量接近 90 万次 |
| [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) | Stability AI，2023 年 11 月 | 主体网络 866M | Stability AI 社区许可，商用需遵循其条款 | 蒸馏版，一到四步就能生成 512×512 的图片 |

### 图像与视频的增强与修复

这类模型不判断图像或视频的内容，而是改善媒体本身，放大分辨率、补全缺失区域、修复人脸、补出中间帧提高帧率。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [Swin2SR](https://huggingface.co/caidas/swin2sr-classical-sr-x2-64) | 2022 年 12 月 | 12M | Apache 2.0 | 图像超分辨率 |
| [Real-ESRGAN](https://huggingface.co/Comfy-Org/Real-ESRGAN) | — | 未标注参数量 | BSD-3 | 面向真实照片的超分，[litert-community](https://huggingface.co/litert-community/real-esrgan-x4v3-litert) 提供官方 LiteRT 版本 |
| [LaMa](https://huggingface.co/opencv/inpainting_lama) | OpenCV 镜像，2025 年 6 月 | 未标注参数量 | 原仓库 Apache 2.0 | 按掩码补全图像缺失区域 |
| [CodeFormer](https://github.com/sczhou/CodeFormer) | 2022 年 | 未标注参数量 | S-Lab 1.0，仅限非商业 | 人脸修复，权重经 GitHub 发布 |
| [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) | hzwer，2021 年起 | 未标注参数量 | MIT | 视频插帧提高帧率，提供低算力的 lite 版本，社区有面向轻量硬件的 [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) 移植 |

### 视频理解模型

视觉语言模型已经能看视频，Qwen3-VL、SmolVLM2、Molmo2 都支持视频输入。下表是另一类视频模型，不经语言模型回答问题，直接输出视频的特征或类别。

| 模型家族 | 维护方与发布时间 | 尺寸档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | Meta，2025 年 5 月 | ViT-L 326M | MIT | 视频特征表示，月下载约 37 万次 |
| [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) | 2022 年 7 月 | 87M | CC-BY-NC 4.0 | 动作识别 |
| [X-CLIP](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot) | Microsoft，2022 年 9 月 | 195M | MIT | 用文字描述类别的零样本视频分类 |
| [深度伪造检测](https://huggingface.co/KoreaPeter/ms-eff-gcvit-deepfake-b0-kodf) | 2026 年 6 月 | 9M | MIT，登记后下载 | 判断视频里的人脸是否为伪造，月下载约 8 万次 |

### 视觉模型发展趋势

1. 视觉语言模型的最小档位不断下探：SmolVLM 有 256M，LFM2.5-VL 有 450M，MiniCPM-V 4.7 的 1B 档能装进手机。通用对话模型也开始自带视觉输入，Qwen3.5 Small 和 Gemma 4 的小档都是原生多模态，两类模型的界线在模糊。
2. 文档识别独立成类：2025 年 10 月到 2026 年 11 月，深度求索、百度、智谱、腾讯、英伟达、IBM 等机构发布了十余个专用模型。智谱的 GLM-OCR 支持 Ollama，腾讯的 HunyuanOCR 1.5 和 PaddleOCR-VL 提供 GGUF 版本。百度的 Unlimited-OCR 月下载约 472 万次，GLM-OCR 约 248 万次。
3. 老模型仍是使用主流：下载量靠前的专用视觉模型多来自 2015 年至 2023 年，CLIP 的 ViT-B/32 月下载约 1607 万次，ViT-Base 约 961 万次，DINOv2-Base 约 448 万次。2025 年以后发布的型号里，SigLIP 2 的 giant 版约 218 万次，SAM 3 约 152 万次。
4. 许可证是这一领域最需要留心的地方：YOLO 系列是 AGPL-3.0，商用要么开源自己的代码，要么购买企业许可；Depth Anything V2 只有 small 档是 Apache 2.0；SegFormer、RMBG 和 InsightFace 的预训练模型仅限非商用；Qwen2.5-VL 的 3B 档仅限研究；SAM 3 和 DINOv3 采用 Meta 自有许可，下载前要提交申请。
5. 视频与图像处理的专用小模型很小，新格式也在跟进：视频特征模型 V-JEPA 2 为 326M，动作识别模型 VideoMAE 为 87M（非商业），2026 年 6 月出现的深度伪造检测模型只有 9M；超分辨率模型 Real-ESRGAN 有了官方 LiteRT 版本。

## 5. 工业时序与传统机器学习模型

工业设备上的数据除了文本、语音和图像，还有按时间先后排列的数值序列：传感器的温度与电流读数、服务器的负载指标、产线的检测记录。本节覆盖与时序和表格数据相关的模型，任务有三类：

- 时序预测：根据历史数据推测未来的取值，例如预测负载、能耗和库存；
- 异常检测：判断某段数据是否反常，用于故障预警和告警降噪；
- 表格分类与回归：数据是一行一条的记录而不是序列，例如设备台账和工单，用于故障归因或质量判定。

时序领域在 2024 年前后出现了自己的预训练基础模型，先用海量序列完成训练，拿到现场后不做训练、直接预测，称为零样本预测。这类模型体积都很小，绝大多数在 500M 参数以下。传统机器学习方法（决策树、梯度提升、经典统计模型）在工业现场仍然是主力，但它们没有可以下载的预训练权重，每个现场要用本地数据训练出自己的模型，产物的来源、格式与运行方式都和神经网络小模型不同。基于图像的外观缺陷检测属于视觉任务，不在本节范围。本节只收录参数量 4B 以下、权重可以下载或可以现场训练的模型。

### 时序预测基础模型

下表按月下载量和影响力列出主要的预训练时序模型，档位以参数量计。

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [Chronos](https://huggingface.co/collections/amazon/chronos-models-and-datasets) | Amazon，2024 年至 2026 年 | 一代 8M–709M；Bolt 9M–205M；二代 120M 与 28M；三代 25M–1.5B | Apache 2.0 | chronos-2 仓库月下载约 9600 万次，大多来自 AutoGluon 工具的自动安装；三代 2026 年 11 月发布，一次性给出多步分位数预测 |
| [TimesFM](https://huggingface.co/collections/google/timesfm-release) | Google | 2.5 版 200M；3.0 版 331M | 2.5 版 Apache 2.0；3.0 版为非商业许可 | 输出分位数预测；2.5 版月下载约 193 万次，3.0 版约 30 万次 |
| [Kronos](https://huggingface.co/NeoQuasar/Kronos-base) | 2025 年 7 月 | mini 4M、small 25M、base 102M，另有约 4M 的分词器 | MIT | 面向金融市场的 K 线数据，即股票和加密货币行情的开盘、最高、最低、收盘与成交量记录；用 45 家全球交易所的数据训练 |
| [IBM Granite 时序系列](https://huggingface.co/collections/ibm-granite/granite-time-series) | IBM，2024 年至 2026 年 | TTM 0.8M–1.4M；PatchTST 385M | TTM 为 Apache 2.0；PatchTST 为 OpenMDW | TTM 是本节参数量最小的预训练模型，2026 年 5 月的 r3 版月下载约 121 万次 |
| [Toto 2.0](https://huggingface.co/collections/Datadog/toto-20) | Datadog，2026 年 4 月 | 4M、22M、313M（另有 1B 和 2.5B） | Apache 2.0 | 从服务器监控指标起家；官方标注 4M 档权重 16 MB，1024 步单次前向约 3.8 毫秒，面向边缘与 CPU 部署 |
| [Sundial](https://huggingface.co/thuml/sundial-base-128m) | 清华 THUML，2025 年 5 月 | 128M | Apache 2.0 | 生成式路线，用约 1 万亿个时间点预训练；2025 年 8 月并入 Apache IoTDB 时序数据库 |
| [Moirai](https://huggingface.co/Salesforce/moirai-2.0-R-small) | Salesforce | 2.0 版 small 11M；1.1 版 small 14M | CC-BY-NC 4.0，仅限非商业研究 | 通用预测路线，2.0 版为解码器结构 |
| [TiRex](https://huggingface.co/NX-AI/TiRex) | NX-AI，2025 年 5 月 | 35M | NXAI 社区许可 | 基于 xLSTM 结构，提供 ONNX 版本 |
| [MOMENT](https://huggingface.co/AutonLab/MOMENT-1-small) | AutonLab，2024 年 | small 38M、base 113M、large 346M | MIT | 一个模型覆盖预测、分类、异常检测和缺失值填补 |
| [t0](https://huggingface.co/theforecastingcompany/t0-gamma) | The Forecasting Company，2026 年 10 月 | gamma 256M | Apache 2.0 | 2026 年新发布的预训练时序模型 |

补充说明：

- **Chronos**：时序类下载量断层第一的模型家族，四代模型全部是 Apache 2.0。分位数预测指同时输出悲观、中性、乐观等多个分位的取值，构成区间而不是单个数；二代起支持协变量，即与预测目标相关的外部变量，例如天气和节假日标记。
- **Toto**：官方的尺寸表标注 22M 档用约七分之一的参数量持平或超过了一代模型的质量，4M 档面向延迟和内存最紧的设备。
- **MOMENT**：把异常检测和缺失值填补做进预训练模型，是本节少数能直接用于异常检测的时序模型。
- **Sundial**：并入 Apache IoTDB 意味着工业用户可以在时序数据库内直接调用预训练模型做预测。

### 时序异常检测

时序异常检测没有通用的预训练模型可选：模型平台上的异常检测相关模型几乎全部是个人或论文的零散项目，没有形成类似其他任务的模型家族格局。工业现场的通行做法是用现场数据现场训练，路线有三条：

1. 经典算法。scikit-learn 内置隔离森林、局部离群因子和单类支持向量机：隔离森林随机切分数据，一个点被越快孤立出来越可能是异常；局部离群因子看一个点周围的密度是否明显低于邻居；单类支持向量机在数据外圈画出一个包裹正常数据的边界。这些算法训练和推理只需要很少的 CPU，在设备上运行没有障碍。
2. 神经网络。常用自编码器：先把数据压缩再还原，还原误差大的时刻就是异常，模型按现场数据训练。预训练时序模型里 MOMENT 提供了异常检测的用法。
3. 设备端工具链。[Edge Impulse](https://docs.edgeimpulse.com/studio/projects/learning-blocks/blocks/anomaly-detection-k-means) 平台把 K-means 聚类和高斯混合模型做成异常检测学习块：前者把数据分成若干簇，离所有簇心都远的点视为异常；后者用几个钟形分布拟合正常数据的范围。训练在云端完成，推理在设备上执行，面向没有机器学习背景的工程师。

### 表格数据基础模型

2025 年起，表格数据出现了自己的基础模型，先在大量数据上预训练，使用时把几十到几百条训练样本直接放进输入，模型在推理时完成学习，不再需要梯度下降的训练过程。对现场来说，这相当于把传统方法的训练环节换成了模型自带的示例输入。

| 模型家族 | 维护方与发布时间 | 4B 以下档位 | 许可证 | 备注 |
| --- | --- | --- | --- | --- |
| [TabPFN](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) | Prior Labs，2025 年 1 月 | v2；3.5（权重 0.3–0.8 GB） | v2 为 Apache 2.0 加署名条款；3.5 为自有许可，研究可用、禁止商用 | 这条路线的开创者；3.5 版 2026 年 9 月发布，需登记后下载 |
| [Mitra](https://huggingface.co/autogluon/mitra-classifier-2) | AutoGluon，2026 年 9 月 | 分类 76M、回归 77M | Apache 2.0 | 只用合成数据预训练，回避了真实数据的授权问题；月下载分类约 27 万次、回归约 49 万次 |
| [sap-rpt-1](https://huggingface.co/SAP/sap-rpt-1-oss) | SAP，2025 年 6 月 | 未公开参数量 | Apache 2.0 | 原名 ConTextTab，预训练引入真实表格的文字语义；需登记后下载 |
| [EXAONE-Tabular](https://huggingface.co/LG-AI-Research/EXAONE-Tabular) | LG AI 研究院，2026 年 7 月 | 分类 20.8M、回归 21.1M | 代码宽松，权重非商业 | 公开评测 TabArena 上分类第一、总榜第二；月下载约 21 万次 |
| [TabFM](https://huggingface.co/google/tabfm-1.0.0-pytorch) | Google，2026 年 6 月 | 未公开参数量 | 非商业许可 | 零样本分类与回归，支持数值列与类别列混合的表格 |
| [Nori](https://huggingface.co/Synthefy/Nori-30M) | Synthefy，2026 年 | 21M–100M | Apache 2.0 | 分类与回归都有发布 |

补充说明：

- **TabPFN**：v2 的许可是 Apache 2.0 加一条署名要求，2026 年 9 月的 3.5 版改为禁止商用的自有许可，商用要向 Prior Labs 购买企业授权。同一开源路线两代之间收紧，是表格领域许可证变化的代表。
- **sap-rpt-1**：与只用合成数据的同类不同，它在预训练中引入了真实表格的文字语义，以保留字段名和取值本身的含义。

### 传统机器学习工具

工业现场的表格与时序任务至今仍以传统方法为主。这些工具本身是程序库，不含预训练模型；在每个现场用本地数据训练，通常几秒到几分钟即可完成，产物是记录模型参数的序列化文件。梯度提升是其中应用最广的算法，把大量浅层决策树依次叠加，每棵新树专门纠正之前所有树的残余误差；决策树是一连串阈值判断，本身可以直接阅读。

| 工具 | 许可证 | 备注 |
| --- | --- | --- |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | BSD-3 | Python 生态的基础机器学习库，分类、回归、聚类与异常检测都有内置实现 |
| [XGBoost](https://github.com/dmlc/xgboost) | Apache 2.0 | 梯度提升树的代表实现 |
| [LightGBM](https://github.com/lightgbm-org/LightGBM) | MIT | 微软的梯度提升实现 |
| [CatBoost](https://github.com/catboost/catboost) | Apache 2.0 | Yandex 的梯度提升实现 |
| [statsmodels](https://github.com/statsmodels/statsmodels) | BSD-3 | ARIMA 等经典统计模型：用序列自身的历史值和误差递推预测 |
| [Prophet](https://github.com/meta/prophet) | MIT | Meta 开源的预测工具，自动拟合年、周、日的季节性和节假日效应 |

传统模型要在设备上长期运行，一般还要做一步转换：

| 工具 | 许可证 | 作用 |
| --- | --- | --- |
| [skl2onnx](https://github.com/onnx/sklearn-onnx) | Apache 2.0 | 把 scikit-learn 模型转成 ONNX 格式，交给 ONNX Runtime 等运行时执行 |
| [Treelite](https://github.com/dmlc/treelite) | Apache 2.0 | 树模型的通用交换与序列化格式，供 C++ 程序在磁盘上存取 |
| [m2cgen](https://github.com/BayesWitnesses/m2cgen) | MIT | 把训练好的模型直接翻译成 C、Java、Go 等语言的源码 |
| [emlearn](https://github.com/emlearn/emlearn) | MIT | 把 scikit-learn 与 Keras 模型翻译成 C99 代码，面向微控制器和嵌入式设备 |

### 与神经网络小模型的差异

- 来源：文本、语音、视觉各节的模型都可以从 Hugging Face 等渠道下载预训练权重直接使用；传统机器学习没有对应的预训练权重，每个现场要用本地数据训练自己的模型，参数随数据变化。时序基础模型是例外，权重可以下载、零样本直接用。
- 格式：神经网络的主流文件格式是 safetensors、GGUF 和 ONNX；传统模型的产物是 pickle 等序列化文件，或者转换后的 ONNX 与源码。[Python 官方文档](https://docs.python.org/3/library/pickle.html)明确警告，加载 pickle 文件会执行其中嵌入的任意代码，把这类文件交给别人使用时，要按可执行程序对待。
- 运行：传统模型推理只涉及查表和四则运算，CPU 即可，不需要 GPU 和加速器，也不需要量化；产物体积与特征数量和树的数量相关，通常远小于神经网络。

### 时序基础模型发展趋势

1. 时序基础模型天然适合边缘设备：本节所有预训练模型都在 4B 以内，绝大多数在 500M 以下，最小的 TTM 只有 0.8M，Toto 2.0 的 4M 档权重仅 16 MB，官方标注面向边缘与 CPU 部署。
2. 许可证在收紧：Chronos、Toto、Kronos、MOMENT、Mitra 是宽松的 Apache 2.0 或 MIT；2026 年发布的新版本里，TimesFM 3.0、TabFM、TabPFN 3.5 与 EXAONE 的权重转入了非商业或自有许可，Moirai 的 CC-BY-NC 从 2024 年延续至今。商用部署前要逐个确认。
3. 异常检测是明显的空白：时序异常检测没有通用预训练模型，现场仍靠经典算法和自编码器现场训练；表格领域则相反，2025 年到 2026 年基础模型快速补齐，TabPFN 之后 Mitra、TabFM、EXAONE、SAP 相继发布。
4. 下载量集中在极少数模型家族：chronos-2 的月下载约 9600 万次，其中大部分来自 AutoGluon 工具的自动安装；其余时序模型多在几万到几百万次，整体热度低于文本和视觉模型。

## 补充资料

这里补充正文没有链接到的网站。

- [Qwen3 官方博客](https://qwen.ai/blog?id=qwen3)：Qwen3 密集模型的尺寸档位与 MoE 型号
- [Qwen3 技术报告](https://arxiv.org/html/2505.09388v1)：密集与 MoE 两种架构，参数量从 0.6B 到 235B
- [Introducing Gemma 3 270M（Google Developers Blog）](https://developers.googleblog.com/en/introducing-gemma-3-270m)：270M 的端侧与微调定位
- [Qwen2.5-Coder 模型家族发布博客](https://qwenlm.github.io/blog/qwen2.5-coder-family)：六档尺寸与各档许可证
- [Gemma 4 模型页（Google）](https://gemma.ai/models/gemma-4)：有效参数设计与上下文长度
- [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license)：商用条款全文
- [MiniCPM4.1 与 MiniCPM4 文档（OpenBMB）](https://openbmb.cn/docs/en/guides/minicpm-text/minicpm4.1-and-minicpm4)：稀疏注意力与 64K 上下文
- [scikit-learn 异常检测文档](https://scikit-learn.org/stable/modules/outlier_detection.html)：隔离森林、局部离群因子与单类支持向量机
