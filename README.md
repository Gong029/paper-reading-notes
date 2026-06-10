[视频抑郁症基础模型.md](https://github.com/user-attachments/files/28777050/default.md)
<h1 align="center">
  <b>文献阅读 </b>
</h1>


### 多模态抑郁症检测# 基于视频检测抑郁症的基础模型全览

基于视频的抑郁症检测主要通过分析面部表情、头部运动、肢体动作等非语言行为特征来识别抑郁状态。随着深度学习技术的发展，该领域的基础模型经历了从传统机器学习到深度学习，再到多模态融合和大模型的演进过程。以下是各类基础模型的详细介绍：

## 一、传统机器学习模型（早期基线）

这类模型依赖**手工提取的特征**，是早期研究的主流，至今仍被用作性能对比的基线。

表格

|          模型          |              核心特点              |                    常用特征输入                     |                典型应用                |
| :--------------------: | :--------------------------------: | :-------------------------------------------------: | :------------------------------------: |
|  **支持向量机 (SVM)**  | 小样本下表现稳定，擅长高维数据分类 | 面部动作单元 (AU)、头部姿态、眼动特征、语音声学特征 | AVEC2013/2014 等早期数据集的二分类任务 |
| **随机森林 / XGBoost** |    抗过拟合能力强，可解释性较好    |              手工提取的多维度统计特征               |     多模态特征融合后的分类 / 回归      |
|      **逻辑回归**      |        简单高效，输出概率值        |                 归一化后的特征向量                  |     抑郁严重程度评分预测 (BDI/PHQ)     |
|    **K 近邻 (KNN)**    |         无需训练，实现简单         |                 距离度量的特征向量                  |         小规模数据集的初步实验         |

## 二、2D 卷积神经网络 (CNN)：空间特征提取

2D CNN 擅长提取单帧图像的空间特征，是视频分析的基础组件，通常与时间模型结合使用。

### 代表模型

1. **VGG 系列 (VGG16/VGG19)**
   - 结构简单，特征提取能力强
   - 常用于提取面部表情的低级和中级特征
   - 缺点：参数量大，计算成本高
2. **ResNet 系列 (ResNet18/34/50)**
   - 引入残差连接，解决深层网络退化问题
   - 是目前最常用的面部特征提取 backbone
   - 可在 ImageNet 预训练后微调，适配抑郁症检测任务
3. **EfficientNet/MobileNet**
   - 轻量级模型，参数量和计算量显著降低
   - 适合部署在移动设备或边缘端
   - 在保证精度的同时提升推理速度

### 典型架构

- **单帧 CNN + 时序池化**：对视频每一帧提取特征，然后通过平均池化或最大池化得到视频级表示
- **局部区域 CNN**：专门针对眼部、嘴部等与抑郁相关的关键面部区域进行特征提取

## 三、3D 卷积神经网络：时空特征联合提取

3D CNN 同时在空间和时间维度上进行卷积操作，能够直接捕捉视频中的动态变化，是视频行为分析的核心模型。

### 代表模型

1. **C3D(3D Convolutional Networks)**
   - 最早的端到端 3D CNN 视频特征提取模型
   - 使用 3×3×3 的卷积核同时处理空间和时间信息
   - 在抑郁症检测中用于提取面部表情的时空特征
2. **I3D(Inflated 3D ConvNet)**
   - 将 2D CNN 的权重 "膨胀" 为 3D，充分利用 ImageNet 预训练知识
   - 性能显著优于 C3D，成为视频分析的标准 backbone
   - 可提取不同时间尺度的动态特征
3. **R(2+1)D**
   - 将 3D 卷积分解为 2D 空间卷积和 1D 时间卷积
   - 计算效率更高，泛化能力更强
   - 适合处理长视频序列
4. **SlowFast 网络**
   - 采用双分支结构：Slow 分支处理低帧率视频，捕捉静态语义；Fast 分支处理高帧率视频，捕捉快速运动
   - 在动作识别任务中表现优异，也被应用于抑郁症检测

## 四、循环神经网络 (RNN) 及其变体：时序建模

RNN 专门用于处理序列数据，能够捕捉视频帧之间的时间依赖关系，通常与 CNN 结合使用。

### 代表模型

1. **LSTM (长短期记忆网络)**
   - 解决了传统 RNN 的梯度消失问题，能够捕捉长期依赖
   - 是抑郁症检测中最常用的时序模型
   - 典型架构：CNN 提取单帧特征 → LSTM 处理时序特征 → 全连接层输出
2. **GRU (门控循环单元)**
   - LSTM 的简化版本，参数量更少，训练速度更快
   - 性能与 LSTM 相当，在资源受限场景下更受欢迎
3. **Bi-LSTM (双向 LSTM)**
   - 同时从正向和反向处理序列，能够捕捉更全面的上下文信息
   - 常用于多模态特征的时序融合

### 改进变体

- **TCN (时序卷积网络)**：基于 1D 卷积的时序模型，比 LSTM 更适合长序列建模，并行计算能力更强
- **CNN-LSTM 混合架构**：结合 CNN 的空间特征提取能力和 LSTM 的时序建模能力，是视频抑郁症检测的经典架构

## 五、Transformer 系列模型：当前主流

Transformer 基于自注意力机制，能够并行处理序列数据并捕捉长距离依赖，已成为视频抑郁症检测的主流模型。

### 单模态视频 Transformer

1. **Vision Transformer(ViT)**
   - 将视频帧分割为图像块，通过自注意力机制建模空间关系
   - 可扩展为视频 Transformer，在帧之间添加时间注意力
2. **TimeSformer**
   - 专门为视频设计的 Transformer，提出了多种时空注意力机制
   - 能够高效处理长视频序列，在多个视频任务上取得 SOTA
3. **VideoMAE**
   - 基于掩码自编码器的自监督视频预训练模型
   - 在少量标注数据上微调即可取得优异性能，非常适合抑郁症检测这种标注数据稀缺的任务

### 多模态 Transformer

多模态 Transformer 能够同时处理视频、音频、文本等多种模态信息，是当前抑郁症检测的研究热点。

1. **Cross-Attention Transformer**
   - 通过跨模态注意力机制建模不同模态之间的关系
   - 典型架构：每个模态有独立的编码器，然后通过跨模态注意力进行融合
2. **Mutual Transformer**
   - 提出了互注意力机制，能够同时建模模态内和模态间的关系
   - 在 D-Vlog 数据集上取得了显著的性能提升
3. **MMFformer**
   - 专门为抑郁症检测设计的多模态融合 Transformer
   - 加入了抑郁通道注意力融合块，提升了对抑郁相关特征的关注度

## 六、最新基础模型

### 1. Mamba (状态空间模型)

- 基于结构化状态空间序列模型，在长时序建模上比 Transformer 更高效
- 计算复杂度为 O (n)，能够处理更长的视频序列
- 代表模型：DepMamba，采用渐进式多模态融合策略，在多模态抑郁症检测任务上表现优异

### 2. 大语言模型 (LLM) 驱动的多模态模型

- 利用大语言模型强大的语义理解和推理能力，融合多模态信息
- 能够提供可解释的诊断结果，生成自然语言报告
- 代表模型：DepressionLLM，采用 "数据生成 - 粗粒度学习 - 细粒度优化" 三阶段架构

## 七、常用基准数据集

模型性能通常在以下公开数据集上进行评估：

- **AVEC 系列 (2013-2019)**：最权威的抑郁症检测数据集，包含临床访谈视频，标注 BDI/PHQ 评分
- **D-Vlog**：包含 YouTube 上的抑郁和非抑郁 vlog 视频，适合社交媒体场景下的检测
- **E-DAIC**：包含远程医疗访谈的多模态数据
- **CMDC**：中文多模态抑郁症数据集

# ---------------------------------------------------------------------------------------------------------------------

---



基于视频的抑郁症检测是典型的**多模态时序任务**，核心依赖面部表情、头部动作、眼神等视觉特征，以及语音韵律、语调、语速等声学特征的联合建模。目前该领域的基础模型可分为**单模态基础模型**（视觉 / 音频）、**通用多模态基础模型**和**心理健康领域专用微调模型**三大类，其中**通用大模型 + 领域微调 + 多模态融合**是当前的主流技术路线，且与你之前研究的 SOTA（自适应最优传输多模型集成）框架高度适配。

## 一、视觉单模态基础模型（核心：面部 + 时序特征提取）

视频抑郁症检测的视觉信号主要来自面部表情、微动作和头部姿态，基础模型分为**帧级特征提取器**和**时序建模模型**两类，通常组合使用。

### 1. 帧级通用视觉基础模型（提取单帧面部特征）

这类模型擅长捕捉细粒度面部视觉差异，是目前视觉分支的主流骨干，尤其适合数据量有限的医疗场景：

- **DINOv2/DINOv3**（Meta）：纯视觉自监督预训练模型，提取的特征判别性极强，在面部表情、微动作识别上远超 CLIP 的视觉编码器，是 SOTA 论文中提升细粒度分类性能的核心组件。**推荐优先使用**，可直接提取面部区域的特征向量，无需微调。
- **CLIP ViT-B/16/L/14**（OpenAI）：视觉 - 语言跨模态模型，视觉编码器具备通用特征提取能力，且能与文本标签做语义对齐，适合零样本 / 少样本场景。缺点是对细粒度面部表情的捕捉弱于 DINO 系列。
- **ConvNeXt**（Meta）：改进的 CNN 架构，在小数据集上的泛化性优于 ViT，适合低资源的抑郁症检测任务。
- **FaceNet/ArcFace**：专门的人脸识别模型，可提取身份无关的面部表情特征，消除个体差异对抑郁症检测的干扰。

### 2. 视频时序建模基础模型（捕捉动作时序变化）

用于建模连续视频帧中表情、动作的动态变化，是区分抑郁与非抑郁状态的关键：

- **VideoMAE v1/v2**（清华大学）：目前性能最强的自监督视频预训练模型，采用掩码自编码器架构，在小样本视频任务上表现优异，适合提取长时序的面部动态特征。
- **SlowFast**（Meta）：双分支架构，分别捕捉慢动作（表情）和快动作（微表情）特征，非常适合抑郁症检测中快慢结合的动作模式。
- **Video Swin Transformer**（微软）：基于窗口注意力的视频 Transformer，计算效率高，适合处理长视频片段。
- **I3D**（DeepMind）：经典的 3D CNN 模型，作为基线模型广泛使用，性能稳定但参数量较大。

## 二、音频单模态基础模型（核心：声学 + 情感特征提取）

语音是抑郁症检测中最具判别性的模态之一（抑郁患者通常语速慢、语调平、停顿多），目前全部采用自监督预训练的语音模型：

- **Wav2Vec 2.0**（Meta）：最经典的自监督语音模型，能从原始音频中提取鲁棒的声学特征，在语音情感识别和抑郁症检测中应用最广泛。
- **WavLM v1/v2**（微软）：在 Wav2Vec 2.0 基础上引入了多任务预训练，对噪声、口音的鲁棒性更强，适合真实场景下的非受控语音数据。
- **HuBERT**（Meta）：通过聚类生成伪标签进行自监督训练，在低资源语音任务上表现优于 Wav2Vec 2.0。
- **Whisper**（OpenAI）：通用语音大模型，不仅能做语音识别，其编码器提取的中间层特征包含丰富的情感和韵律信息，可同时用于文本转录和声学特征提取。
- **SpeechT5**（微软）：统一的语音 - 文本预训练模型，支持同时提取声学特征和文本特征，适合多模态融合。

## 三、通用多模态基础模型（核心：音视频 - 文本跨模态对齐）

多模态融合是当前视频抑郁症检测的性能天花板，这类模型预训练时就对齐了音视频和文本模态，天然适合零样本 / 少样本的医疗任务，且能直接与 SOTA 的多模型集成框架结合：

- **VideoCLIP**（Meta）：首个大规模音视频 - 文本对比预训练模型，将视频、音频和文本映射到同一特征空间，支持零样本的视频分类和检索，是多模态抑郁症检测的首选基础模型。
- **CLAP**（微软）：音频 - 文本对比预训练模型，擅长音频事件和情感的语义对齐，可与 CLIP 的视觉分支结合，实现音视频多模态融合。
- **AV-CLIP**（字节跳动）：专门优化的音视频 - 文本对齐模型，在视频情感识别任务上性能优于 VideoCLIP。
- **BLIP-2**（Salesforce）：采用 Q-Former 架构实现图文跨模态对齐，可灵活接入任意视觉编码器（如 DINOv3）和大语言模型，适合构建定制化的多模态抑郁症检测系统。
- **GPT-4V/Gemini/Qwen-VL**：通用大语言多模态模型，支持端到端的视频输入和自然语言推理，可直接输出抑郁症评估结果。优点是无需微调即可使用，缺点是成本高、可解释性差、无法处理长视频，目前主要用于辅助诊断。

## 四、心理健康 / 抑郁症专用领域微调模型

通用基础模型在医疗领域的泛化性较差，因此研究者通常在专业抑郁症数据集上对通用模型进行微调，得到领域专用模型：

### 1. 单模态专用模型

- **Depression-BERT/MentalBERT**：在心理健康文本语料上微调的 BERT 模型，用于处理语音转录后的文本特征。
- **Depression-Wav2Vec**：在 DAIC-WOZ 等抑郁症数据集上微调的 Wav2Vec 2.0 模型，专门提取抑郁症相关的声学特征。
- **EmoWav2Vec**：在情感语音数据集上微调的 Wav2Vec 2.0 模型，可作为抑郁症检测的预训练骨干。

### 2. 多模态专用模型

- **MM-Depression**：基于 CLIP 和 Wav2Vec 2.0 构建的多模态抑郁症检测模型，在 DAIC-WOZ 数据集上取得了 SOTA 性能。
- **AVEC 挑战赛系列模型**：AVEC（Audio/Visual Emotion Challenge）是抑郁症检测领域最权威的赛事，每年的冠军模型（如 AVEC 2014、2019 的多模态融合模型）都是重要的基准。
- **Med-VL-Depression**：在医疗多模态数据上微调的视觉 - 语言模型，专门用于精神疾病的视频诊断。
- **CONCH/PLIP**：虽然是病理图像模型，但部分研究将其扩展到医疗视频领域，用于提取医学相关的视觉特征。

## 五、经典基线模型（非大模型，常用作对比）

在大模型普及之前，这些模型是抑郁症检测的主流，目前仍作为基线广泛使用：

- 传统机器学习：SVM、随机森林、XGBoost（基于手工提取的特征，如 HOG、LBP、MFCC）
- 深度学习：CNN-LSTM（提取帧级特征后用 LSTM 建模时序）、3D CNN（如 C3D）、TCN（时序卷积网络）

## 六、模型选择与融合建议（结合你的 SOTA 研究）

基于你之前研究的**自适应最优传输多模型集成框架**，推荐以下模型组合，可直接套用 SOTA 的方法流程：

1. **零样本 / 少样本场景**：
   - 视觉分支：CLIP ViT-L/14 + DINOv3（提取互补的语义和细粒度视觉特征）
   - 音频分支：CLAP + Whisper（提取声学和文本特征）
   - 多模态分支：VideoCLIP（提供全局音视频语义对齐）
   - 用 SOTA 框架自适应融合上述 5 个模型的输出，无需任何微调即可获得显著性能提升。
2. **全监督场景**：
   - 视觉分支：VideoMAE v2（提取时序视觉特征）
   - 音频分支：WavLM v2（提取鲁棒声学特征）
   - 文本分支：MentalBERT（处理语音转录文本）
   - 先分别微调各单模态模型，再用 SOTA 框架融合它们的概率输出，性能优于传统的注意力融合和加权平均。

## 七、常用基准数据集

训练和评估上述模型的核心数据集：

- **DAIC-WOZ**：最常用的抑郁症检测数据集，包含 189 个受试者的访谈视频、音频和文本，标注有 PHQ-8 量表得分。
- **AVEC 2013-2019**：系列挑战赛数据集，包含抑郁症、焦虑症等精神疾病的多模态数据。
- **E-DAIC**：DAIC-WOZ 的扩展数据集，包含更多受试者和更长的访谈视频。
- **D-Vlog**：你之前关注的抑郁症 Vlog 数据集，包含真实场景下的用户视频，更贴近实际应用。

需要我帮你整理一份**基于 SOTA 框架的视频抑郁症检测模型融合代码模板**（包含 CLIP、DINOv3、Wav2Vec 2.0 的特征提取和自适应最优传输融合）吗？
| Year | Journal | Title  | Paper | Code | framework |
| ---- | ----- | ------ | ----- | ----- | ---- |
| **2025** | **TAFFC** | **Mitigating Symptom Heterogeneity in Multimodal Depression Estimation via Level Separation and Deviation Regression** |  | [GtiHub](https://github.com/LIU70KG/CDLD) | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512162928340.png" alt="image-20260512162928340" style="zoom: 25%;" /> |
| **2023** | **TAFFC** | **Multimodal Spatiotemporal Representation for Automatic Depression Level Detection** |  |  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512163023680.png" alt="image-20260512163023680" style="zoom:25%;" /> |
| **2026** | **TCSVT** | **Multimodal Local Global Interaction Networks for Automatic Depression Severity Estimation** |                                                              |  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512163239277.png" alt="image-20260512163239277" style="zoom:25%;" /> |
| **2026** | **TAFFC** | **Bi-CFNet: A Multi-Task Audiovisual Framework with Visual Enhancement and Cross-Feedback for Depression Detection** | |  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164236592.png" alt="image-20260512164236592" style="zoom:25%;" /> |
| **2024** | **arXiv** | **Investigating Acoustic-Textual Emotional Inconsistency Information for Automatic Depression Detection** | |  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164504046.png" alt="image-20260512164504046" style="zoom:25%;" /> |
| **2025** | **TCSVT** | **DEP-Former: Multimodal Depression Recognition Based on Facial Expressions and Audio Features via Emotional Changes** |                                                              | [GtiHub](https://github.com/QLUTEmoTechCrew/DEP-Former)      | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164557304.png" alt="image-20260512164557304" style="zoom:25%;" /> |
| **2026** | **TCSVT** | **Dep-MAP: A Multi-level Alignment Framework with Semantic Prototypes for Video-based Automatic Depression Assessment** |                                                              | [GtiHub](https://github.com/QLUTEmoTechCrew/DepMap)         | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164635341.png" alt="image-20260512164635341" style="zoom:25%;" /> |
| **2026** | **Neurocomputing** | **STAD-GWR: Continual learning for depression video diagnosis via spatial-temporal attention distillation and gradient-weight-aware regularization** |                                                              | [GtiHub](https://github.com/CaiDT/STAD-GWR)                  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164710075.png" alt="image-20260512164710075" style="zoom:25%;" /> |
| **2026** | **Knowledge-Based Systems** | **MPCF: Multi-stage progressive cross-modal fusion for depression severity prediction using audio-Visual modalities** |                                                              |  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164751263.png" alt="image-20260512164751263" style="zoom:25%;" /> |
| **2025** | **AAAI** | **DepMGNN: Matrixial Graph Neural Network for Video-based Automatic Depression Assessment** |                                                              | [GtiHub](https://github.com/AffectAI/MGNN)                   | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512164932015.png" alt="image-20260512164932015" style="zoom:25%;" /> |
| **2026** | **TAFFC** | **Modeling Multimodal Depression Diagnosis From the Perspective of Local Depressive Representation** |                                                              |  | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512165002290.png" alt="image-20260512165002290" style="zoom:25%;" /> |
| **2025** | **SMC** | **MMFformer: Multimodal Fusion Transformer Network for Depression Detection** |                                                              | [GtiHub](https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection) | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512165055260.png" alt="image-20260512165055260" style="zoom:25%;" /> |
| **2025** | **TCSVT** | **Facial Depression Estimation via Multi-Cue Contrastive Learning** |                                                              | [GtiHub](https://github.com/xkwangcn/MCCL.git)               | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512165117978.png" alt="image-20260512165117978" style="zoom:25%;" /> |

### 视频理解

| Year     | Journal  | Title                                                        | Paper | Code                                          | framework                                                    |
| -------- | -------- | ------------------------------------------------------------ | ----- | --------------------------------------------- | ------------------------------------------------------------ |
| **2025** | **CVPR** | **Re-thinking Temporal Search for Long-Form Video Understanding** |       | [GitHub](https://longvideohaystack.github.io) | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512162421896.png" alt="image-20260512162421896" style="zoom:25%;" /> |
| **2025** | **CVPR** | **M-LLM Based Video Frame Selection for Efficient Video Understanding** |       |                                               | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512162444538.png" alt="image-20260512162444538" style="zoom:25%;" /> |

### 多模态情绪识别 

| Year     | Journal   | Title                                                        | Paper | Code | framework                                                    |
| -------- | --------- | ------------------------------------------------------------ | ----- | ---- | ------------------------------------------------------------ |
| **2026** | **TPAMI** | **Decoupled Hierarchical Distillation for Multimodal Emotion Recognition** |       |      | <img src="D:/projectsDemo/TyporaNotes/Typora--images/image-20260512162252707.png" alt="image-20260512162252707" style="zoom:25%;" /> |

### 联邦学习

| Year     | Journal  | Title                                                        | Paper | Code                                        |
| -------- | -------- | ------------------------------------------------------------ | ----- | ------------------------------------------- |
| **2024** | **BIBM** | **FACMIC: Federated Adaptative CLIP Model for Medical Image Classification** |       | [GtiHub](https://github.com/AIPMLab/FACMIC) |

### 其他

| Year | Journal | Title                                                        | Paper | Code                                           |
| ---- | ------- | ------------------------------------------------------------ | ----- | ---------------------------------------------- |
|      |         | **Exploiting the Intrinsic Neighborhood Semantic Structure for Domain Adaptation in EEG-based Emotion Recognition** |       | [GitHub](https://github.com/YYingDL/NSAL-DGAT) |

### 视频分割

### 图像分割
