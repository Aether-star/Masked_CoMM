这份 README 文件旨在为 Claude 4.5 提供完整的背景信息，使其能够深度理解 **CoMM（Contrastive MultiModal）** 论文的理论核心及 **Trifeatures** 受控实验的设计逻辑。通过此文件，Claude 4.5 将能够将这一套严谨的偏信息分解（PID）验证体系迁移至 **Calandra 视触觉数据集** 任务中。

---

# README: 基于 CoMM 理论的视触觉多模态协同表征实验手册

1. 核心理论：偏信息分解 (PID) 

CoMM 论文指出，人类感知是多感官集成的结果 。传统的对比学习（如 CLIP, MViTac）主要学习模态间的共享或冗余信息，而忽略了多模态交互的其他方式 。

1.1 数学定义 

对于两个随机模态变量  和感知任务 ，互信息  可分解为四个项：


* 
**冗余 (Redundancy, )**：当任务可以通过任一模态单独完成时，该信息是冗余的 。


* 
**唯一性 (Uniqueness, )**：当信息仅存在于某一特定模态中时，该信息是唯一的 。


* 
**协同性 (Synergy, )**：当两种模态互补，必须同时存在才能完成任务时，产生协同性 。



1.2 训练目标 

CoMM 的损失函数通过最大化增强版本之间的互信息来捕捉所有项：


其中  负责捕获全信息（含协同性）， 负责捕获单模态相关信息（冗余+唯一性）。

---

2. Trifeatures 受控实验逻辑 

为了验证模型对上述四项的提取能力，论文在合成数据集 Trifeatures 上设计了受控实验 ：

### 2.1 任务设置

* 
**冗余项 (R)**：设定两张图片的“形状”相同，任务是预测形状。由于形状在双模态中均存在，模型应能完美提取  。


* 
**唯一项 ()**：设定纹理在不同模态中独立，任务是预测特定模态的纹理。由于信息不共享，这测试了模型保留唯一性的能力 。


* 
**协同项 (S)**：定义映射 （如：条纹一定是红色）。训练集只包含符合  的对（偏置采样）。测试任务是判断视触觉对是否符合映射 。由于单看颜色或单看纹理均无法判断，这强制模型学习协同逻辑 。



---

## 3. 待实施任务：Calandra 视触觉数据集迁移

我们需要将上述逻辑迁移到真实的机器人抓取数据集 **Calandra** 上。

### 3.1 实验协议 (Object-wise Split)

* **训练集**：32 个物体类别。
* **测试集**：8 个训练阶段完全未见过的物体类别。
* **目标**：评估模型在面对“开放世界”新物体时的物理规律泛化能力。

### 3.2 定性探测任务 (Qualitative Probes)

请 Claude 4.5 实现以下四个线性探测实验：

1. **任务 R (冗余项)：物理类别预测**
* 标签：将 40 种物体聚类（如：硬质几何体、软质物体、硬质自然物）。
* 逻辑：视觉看形状，触觉摸硬度，两者均可判定类别。


2. **任务  (视觉唯一项)：物体颜色分类**
* 标签：基于物体名称（如 red_apple）重新标注颜色。
* 逻辑：颜色仅视觉可见，触觉应无法判定。


3. **任务  (触觉唯一项)：精细纹理梯度识别**
* 标签：手动标注纹理分级（0-极光滑、1-细微纹理、2-显著粗糙）。
* 逻辑：GelSight 传感器对微观纹理的感知应远强于视觉。


4. **任务 S (协同项)：抓取成功预测 (Grasp Success)**
* 标签：使用数据集自带的 `success/failure`。
* 逻辑：抓取成功依赖于“视觉对准中心”与“触觉力反馈稳固”的逻辑匹配。



---

## 4. 模型创新点：渐进式 Token 掩码 (Progressive Masking)

为了增强协同项  的提取，我们在 CoMM 架构中引入以下改进：

* **动态掩码调度器**：在预训练期间，Token 掩码比例由 30% 线性增长至 60%。
* **设计动机**：通过人为制造信息缺失（模拟视觉遮挡），迫使模型在单一模态残缺时通过注意力机制挖掘对侧模态的补偿逻辑。

---

### 给 Claude 4.5 的指令 (Prompts)

请基于以上 README，协助我执行以下工作：

<!-- 1. **标签生成**：根据提供的物体列表，补全颜色、纹理梯度和物理类别标签。
2. **代码修改**：在 `generate_dataset.py` 中支持多标签返回，并实现 **Object-wise Split** 逻辑。
3. **实验训练**：编写线性探测脚本，分别输出视觉分支、触觉分支和融合分支在上述 R, U, S 任务上的表现。
4. **结果论证**：分析 Masked_CoMM 相比 Baseline 在  任务上的提升，并结合 PID 理论给出学术解释。 -->


\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{geometry}
\geometry{a4paper, margin=1in}

\title{README: 基于 CoMM 理论的视触觉多模态协同表征实验手册}
\author{科研协作任务指南}
\date{2026年2月}

\begin{document}

\maketitle

\section{核心理论：偏信息分解 (PID)}
根据 CoMM 论文的研究，传统的对比学习方法（如 MViTac）高度依赖于模态间的共享或冗余信息，往往忽略了更为复杂的模态交互方式 [cite: 381, 383]。本项目旨在通过偏信息分解（Partial Information Decomposition, PID）理论对多模态互信息进行重构，以捕捉更深层的关联 [cite: 451]。

\subsection{数学定义}
对于两个随机模态变量 $X_1, X_2$ 与感知任务 $Y$，其全互信息 $I(X_1, X_2; Y)$ 可分解为四个独立项之和 ：
\begin{equation}
    I(X_1, X_2; Y) = R + S + U_1 + U_2
\end{equation}

\begin{itemize}
    \item \textbf{冗余 (Redundancy, $R$)}：任务信息同时存在于多个模态中，可通过任一单模态独立完成（如物体的几何形状识别） [cite: 438, 467]。
    \item \textbf{唯一性 (Uniqueness, $U_1, U_2$)}：任务相关信息仅存在于某一特定模态中（如视觉感知的颜色、触觉感知的精细纹理） [cite: 439, 466]。
    \item \textbf{协同性 (Synergy, $S$)}：模态间具有互补性，必须同时存在才能推断出完整的任务结果（如复杂的抓取成功预测） [cite: 440, 468]。
\end{itemize}

\subsection{训练目标}
CoMM 的损失函数通过最大化多模态特征增强版本之间的互信息来捕捉上述所有信息项 [cite: 385, 544]：
\begin{equation}
    \mathcal{L}_{CoMM} = \mathcal{L}_{total} + \sum_{i=1}^{n} \mathcal{L}_i
\end{equation}
其中，$\mathcal{L}_{total} = -\hat{I}_{NCE}(Z', Z'')$ 负责捕获包含协同性 $S$ 在内的全项信息，而 $\mathcal{L}_i$ 则负责捕获与单模态相关的冗余及唯一性信息 [cite: 547]。

\section{Trifeatures 受控实验逻辑}
为验证模型对 PID 四项指标的提取能力，本项目参考 CoMM 在合成数据集 Trifeatures 上的受控实验设计 [cite: 556, 597]：
\begin{itemize}
    \item \textbf{冗余项 (R)}：设定两张图片的“形状”属性相同，任务为预测形状。
    \item \textbf{唯一项 ($U_1, U_2$)}：设定纹理模态相互独立，任务为预测特定模态的纹理特征。
    \item \textbf{协同项 (S)}：定义一种跨模态映射 $M$（例如：条纹特征必须对应红色特征），训练集仅包含符合 $M$ 的正样本。任务是判断视触觉对是否符合该映射 $M$ [cite: 619]。
\end{itemize}

\section{待实施任务：Calandra 视触觉数据集迁移}
本项目旨在将上述理论逻辑迁移至真实的机器人视触觉数据集 Calandra 上 [cite: 157]。

\subsection{实验协议 (Object-wise Split)}
\begin{itemize}
    \item \textbf{划分方案}：采用训练集 32 个物体、测试集 8 个未见物体的划分方式。
    \item \textbf{目标}：评估模型在面对“开放世界”中未知物体（Unseen Objects）时的泛化能力，证明模型掌握的是物理规律而非单纯的特征记忆 [cite: 202, 205]。
\end{itemize}

\subsection{定性探测任务 (Qualitative Probes)}
针对以下四个线性探测（Linear Probing）任务编写实验代码 [cite: 179]：

\begin{table}[h]
\centering
\caption{线性探测实验设计}
\begin{tabular}{@{}lll@{}}
\toprule
\textbf{任务项} & \textbf{任务名称} & \textbf{逻辑说明} \\ \midrule
任务 R & 物理类别预测 & 将物体聚类为硬质几何、软质、自然物体。视觉看形状，触觉摸硬度。 \\
任务 $U_{vis}$ & 物体颜色分类 & 基于物体名称重新标注颜色。颜色仅视觉可见，触觉分支应无法判断。 \\
任务 $U_{tac}$ & 纹理梯度识别 & 分为极光滑、细微纹理、显著粗糙。触觉感知的权重应远强于视觉。 \\
任务 S & 抓取成功预测 & 依赖“视觉对准中心”与“触觉力反馈稳固”的逻辑匹配 [cite: 157, 159]。 \\ \bottomrule
\end{tabular}
\end{table}

\section{模型创新点：渐进式 Token 掩码 (Progressive Masking)}
为增强协同项 $S$ 的提取能力，我们在多模态融合架构中引入动态遮蔽机制：
\begin{itemize}
    \item \textbf{动态掩码调度器}：在预训练期间，Token 的掩码比例从初始的 30\% 线性增长至 60\%。
    \item \textbf{设计动机}：通过人为制造单模态信息缺失，迫使模型在信息残缺的情况下，通过注意力机制挖掘另一模态的补偿逻辑，从而强化模型对协同推理能力的掌握 [cite: 539, 730]。
\end{itemize}

\end{document}