> 论文：Denoising Diffusion Probabilistic Models

本文介绍生成领域的一种重要范式：扩散模型。该论文并非首次提出扩散模型，但是其算法DDPM是扩散模型被广泛采用的一个奠基之作。

先介绍文中涉及的符号定义：

| 符号 | 说明 | 符号 | 说明 |
| :---: | :---: | :---: | :---: |
| $x_0$ | 真实的、清晰的原始数据 | $p(x_T)$ | 经过$T$步加噪后的数据$x_T$的概率密度，即纯噪声，一般设为正态高斯分布，是去噪过程的起点 |
| $x1, x2, ..., x_T$ | 逐步加噪后的数据 | $p_\theta(x_{t-1}\|x_t)$ | 给定当前带噪数据$x_t$，一步去噪后的数据$x_{t-1}$的概率密度 |
| $x_{0:T} = (x_0, x_1, ..., x_T)$ | 初始数据 + 逐步加噪数据 | $p_\theta(x_{0:T})$ | 从纯噪声$x_T$到清晰图像$x_0$轨迹的联合概率密度 |
| $q(x_0)$ | 清晰数据概率密度，即训练集等真实数据概率密度，无法直接获取 |  |  |
| $q(x_{0:T})$ | 包含初始数据$x_0$在内，完整数据轨迹联合概率密度。如猫到纯噪声、狗到纯噪声轨迹的联合概率密度 |  |  |
| $q(x_{1:T}\|x_0)$ | 给定特定初始数据$x_0$，加噪轨迹联合概率密度。如给定猫，从猫到纯噪声，带噪数据轨迹的联合概率密度 |  |  |
| $q(x_t \| x_{t-1})$ | 给定某上一步带噪数据$x_{t-1}$，加噪后数据$x_t$的概率密度 |  |  |
| $q(x_t\|x_0)$ | 给定特定初始数据$x_0$，经过$t$次加噪后的数据$x_t$的概率密度 |  |  |

# 一、扩散模型
扩散模型是一种潜变量模型，并不直接对初始数据集分布$p(x_0)$建模，而是通过定义一个前向加噪的马尔可夫链，并对具备马尔可夫链性质反向去噪过程建模。其中：

## 1、加噪过程

$$
q(x_{1:T}|x_0)  = \prod_{t=1}^{T}q(x_t|x_{t-1})
$$


- 逐步加噪方程：$q(\mathbf{x}_t|\mathbf{x}_{t-1}) := \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t}\mathbf{x}_{t-1}, \beta_t\mathbf{I})$
- 方差调度参数（Variance Schedule）：$\beta_t​$控制每一步加多少噪声；


对原始图像$x_0$逐步加噪到第$t$步，不用实际逐步加噪，可以通过下面公式快速得到：

$$
\begin{align*}
q(\mathbf{x}_t|\mathbf{x}_0) &= \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1 - \bar{\alpha}_t)\mathbf{I}) 
\\
\\
\iff \mathbf{x}_t &= \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_o
\end{align*}
$$


其中，$\alpha_t := 1 - \beta_t \quad \text{and} \quad \bar{\alpha}_t := \prod_{s=1}^t \alpha_s$

> 加噪过程公式推导见附录的"1、加噪/前向过程"。


## 2、去噪过程




$$
p_\theta(x_{0:T})  = p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}|x_{t})
$$

其中，$p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t) := \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t))$ ，通过网络拟合去噪过程。可以理解（非实际训练）为输入当前带噪图像$x_t$，网络预测略微减小噪声后的图像分布中心$\mu_\theta$，图像分布中心不断向真实数据分布（流型）移动，从而最终得到干净图像。

> 去噪过程公式推导见附录的"2、去噪/逆向过程"。


## 3、损失函数
从损失函数$- \mathbb{E}_{q(x_0)} [\log p_\theta(x_0)]$（理解为建模得到的概率密度与清晰数据概率密度一致）出发，得到：




$$
\begin{aligned}
Loss = \mathbb{E}_{q(x_{0:T})} \Bigg[ 
\underbrace{D_{\mathrm{KL}}(q(\mathbf{x}_T|\mathbf{x}_0) \,\|\, p(\mathbf{x}_T)) \vphantom{\sum_{t>1}}}_{\textstyle L_T} 
+ \underbrace{\sum_{t>1} D_{\mathrm{KL}}(q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0) \,\|\, p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t))}_{\textstyle L_{t-1}} 
- \underbrace{\log p_\theta(\mathbf{x}_0|\mathbf{x}_1) \vphantom{\sum_{t>1}}}_{\textstyle L_0} 
\Bigg]
\end{aligned}
$$

其中后验分布为：

$$
\begin{aligned}
q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0) &= \mathcal{N}(\mathbf{x}_{t-1}; \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0), \tilde{\beta}_t\mathbf{I}) \\
\text{where} \quad 
\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) &= \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t}\mathbf{x}_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\mathbf{x}_t \\
\tilde{\beta}_t &= \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t
\end{aligned}
$$



> 损失函数$Loss$的推导见附录的"3、推导损失函数"；后验分布的推导见附录的"推导后验分布闭式解"。
# 二、损失函数分解
下面逐项拆解损失函数中的三部分。

## 1、$L_T$


尽管加噪过程的$\beta_t$可以学习（如VAE中），论文中将其设置为固定值。进而，1）$q(x_T|x_0)$分布确定：经过$T$步加噪后，为标准正态分布；2）$p(x_T)$分布确定，为纯噪声，为标准正态分布。因此$L_T$中无可学习参数。



## 2、$L_{t-1}$
去噪过程可以学习均值和方差，但论文选择只学习均值，不学习方差，即$\boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t)$为$\sigma_t^2 \mathbf{I}$，即$p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t) := \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I})$。论文分别尝试了两种选择：$\sigma_t^2 = \beta_t$、$\sigma_t^2 = \tilde{\beta}_t = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t$，发现效果类似。

1）损失函数。因为，$q(x_{t-1}|x_t,x_0)$、$p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)$均为正态分布，根据两个多维高斯分布的KL散度计算公式，得到$L_{t-1}$的闭式解：

$$
L_{t-1} =\mathbb{E}_{\mathbf{x}_0 \sim q(\mathbf{x}_0), \mathbf{x}_t \sim q(\mathbf{x}_t|\mathbf{x}_0)} \left[ \frac{1}{2\sigma_t^2} \| \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \|^2 \right] + C
$$

> 闭式解推导过程见附录的"5、推导$L_{t-1}$"。







2）重参数化损失函数：

$$
L_{t-1} = \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{\beta_t^2}{2\sigma_t^2 \alpha_t (1 - \bar{\alpha}_t)} \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, t) \right\|^2 \right]
$$

> 重参数化损失函数推导过程见附录的""。
## 3、$L_0$
在整个去噪过程中，网络输出的均值各维度都为浮点数。但是，在最后一步，为了计算离散数据（图像）概率$L_0$，为此，论文通过如下公式计算$L_0$：

$$
\begin{aligned}
p_\theta(\mathbf{x}_0|\mathbf{x}_1) &= \prod_{i=1}^D \int_{\delta_-(x_0^i)}^{\delta_+(x_0^i)} \mathcal{N}(x; \mu_\theta^i(\mathbf{x}_1, 1), \sigma_1^2) \, dx  \\
where  \quad \quad
\delta_+(x) &= \begin{cases} \infty & \text{if } x = 1 \\ x + \frac{1}{255} & \text{if } x < 1 \end{cases} \qquad  \\
\delta_-(x) &= \begin{cases} -\infty & \text{if } x = -1 \\ x - \frac{1}{255} & \text{if } x > -1 \end{cases} \nonumber
\end{aligned}
$$


# 三、训练模型 && 生成图像
理论上通过第二章各模块，得到对应精确匹配标签，即可进行模型训练，但是在实践中，发现使用如下损失函数，效果更好：

$$
L_{\text{simple}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, t) \right\|^2 \right]
$$



对应项：

- $t=1$时：
- $t>1$时：

论文看来，$L_{t-1}$前的权重项在$t$很小（早期去噪）时，前面的系数极大，在$t$很大（晚期去噪）时，系数极小。这导致网络在早期（去很少的噪声）时 Loss 很大，晚期（去很大的噪声）时 Loss 很小。从而导致网络专注于学习如何去除那微小的简单噪声，而忽略了困难的大噪声。去掉权重后，变相地降低$t$很小时的 Loss 权重，从而让网络同样学习如何去除困难噪声。

基于损失函数，得到训练过程、生成图像过程如下：

1、训练模型

- 从真实数据集中随机采样一个批次（Batch）的干净图像$x_0$；
- 在$1$到$T$之间随机采样一个时间步$t$；
- 从标准正态分布中随机采样与图像同维度的噪声$\epsilon \in N(0,I)$；
- 根据前向过程的重参数化公式，构造带噪图像$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}_o$；​
- 将$x_t$和$t$输入给神经网络$\epsilon_\theta$，计算预测噪声与真实噪声的均方误差MSE，即 $L_{\text{simple}}(\theta)$；
- 反向传播计算梯度，更新网络参数 θθ，重复上述步骤直到收敛；

2、生成图像

-  从标准正态分布中随机采样与图像同维度的噪声$x_T\in N(0,I)$；
-  设置时间步从$T$递减循环到$1$（即$t=T,T−1,…,1$），依次执行：1）将当前图像$x_t$和时间$t$输入训练好的神经网络，得到预测噪声$\epsilon_\theta(x_t,t)$；2）根据去噪公式计算上一时刻的均值：$\boldsymbol{\mu}_\theta = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right)$；​3）如果$t>1$，则从标准正态分布中采样一个随机噪声$z$，并加上方差项，得到上一步图像：$\mathbf{x}_{t-1} = \boldsymbol{\mu}_\theta + \sigma_t \mathbf{z}$；4）如果$t=1$，则直接无噪声输出最终均值作为干净图像：$x_0=μ_\theta$；
-  输出最终生成的干净图像$x_0$​，通常需从$[−1,1]$映射回$[0,255]$的像素范围；

# 附录

## 1、加噪/前向过程

$$
\begin{align}
q(x_{0:T})                                                                                
&= q(x_{1:T}|x_0) \cdot q(x_0)                                                    \nonumber    \\
&= q(x_{2:T}|x_0,x_1) \cdot q(x_1|x_0) \cdot q(x_0)            \nonumber    \\
& \  ...                                                                                                   \nonumber    \\
&= q(x_T|x_{0:T-1}) \cdot q(x_{T-1}|x_{0:T-2}) \ ... q(x_2|x_1, x_0) \cdot q(x_1|x_0) \cdot q(x_0)                                                              \nonumber   \\ 
&= q(x_T|x_{T-1}) \cdot q(x_{T-1}|x_{T-2}) \ ... \ q(x_2|x_1) \cdot q(x_1|x_0) \cdot q(x_0)     && \scriptstyle\text{前向马尔可夫}   \nonumber  \\
&= q(x_0)\prod_{t=1}^{T}q(x_t|x_{t-1})                                    \nonumber    \\

\Rightarrow 
q(x_{1:T}|x_0) &=  \frac{q(x_{0:T})}{q(x_0)} = \prod_{t=1}^{T}q(x_t|x_{t-1})
\end{align}
$$

## 2、去噪/逆向过程
$$
\begin{align}
p_\theta(x_{0:T})                                                                                       \nonumber
&= p(x_{0:T-1}|x_T) \cdot p(x_T)                                                   \nonumber      \\
&= p(x_{0:T-2}|x_{T-1},x_{T}) \cdot p(x_{T-1}|x_T) \cdot p(x_T)      \nonumber      \\
& \ ...                  \nonumber     \\
&= p(x_0|x_{1:T}) \cdot p(x_1|x_{2:T}) \cdot p(x_2|x_{3:T})...p(x_{T-1}|x_T) \cdot p(x_T)                           \nonumber    \\
&= p(x_0|x_1) \cdot p(x_1|x_2) \cdot p(x_2|x_3)...p(x_{T-2}|x_{T-1}) \cdot p(x_{T-1}|x_T) \cdot p(x_T)  && \scriptstyle\text{逆向马尔可夫}   \nonumber    \\
&= p(x_T)\prod_{t=1}^{T}p(x_{t-1}|x_{t})
\end{align}
$$





## 3、推导损失函数


首先：

$$
\begin{aligned}
-\log p_\theta(x_0) 
&= -\log \int p_\theta(x_{0:T}) dx_{1:T}   \\
&=  -\log \int q(x_{1:T}|x_0) \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \, dx_{1:T}  && \scriptstyle\text{引入重要性采样分布}   \\
&= -\log \left[ \mathbb{E}_{q(x_{1:T}|x_0)} \left( \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \right) \right]    \\
&\le - \ \mathbb{E}_{q(x_{1:T}|x_0)} \left[ \log \left( \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \right) \right] && \scriptstyle\text{应用 Jensen 不等式，}\log\text{为凹函数} \\
&= - \mathbb{E}_{q(x_{1:T}|x_0)} \left[ \log \left( p(x_T) \prod_{t=1}^T \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})} \right) \right] && \scriptstyle\text{代入前/后向公式，即等式3、4}  \\
&= - \mathbb{E}_{q(x_{1:T}|x_0)} \left[ \log p(x_T) + \sum_{t=1}^T \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})} \right]  = \text{ELBO}
\end{aligned}
$$
因此：

$$
\def\rowstrut{\vphantom{\mathbb{E}_{q(x_{1:T}|x_0)} \left[ \log p(x_T) + \sum_{t=1}^T \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})} \right]}}
\begin{aligned}
L &= - \mathbb{E}_{q(x_0)} [\log p_\theta(x_0)] \rowstrut \\
&\le - \mathbb{E}_{q(x_0)} \mathbb{E}_{q(x_{1:T}|x_0)} \left[ \log p(x_T) + \sum_{t=1}^T \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})} \right] \\
&= - \mathbb{E}_{q(x_{0:T})} \left[ \log p(x_T) + \sum_{t=1}^T \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})} \right] \rowstrut \\
&= - \mathbb{E}_{q(x_{0:T})} \left[ \log p(x_T) + \log \frac{p_\theta(x_0|x_1)}{q(x_1|x_0)} + \textcolor{green}{\underbrace{\sum_{t=2}^T \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})}}_{\textstyle A}} \right] = K && \scriptstyle\text{将 } t=1 \text{ 项单独拆出}
\end{aligned}
$$



变形第三项：

$$
\def\rowstrut{\vphantom{\int q_\theta(x_0)\cdot\log\left[\int q(x_{1:T}|x_0)p(x_T)\cdot\prod_{t=1}^{T}\frac{p(x_{t-1}|x_t)}{q(x_t|x_{t-1})}dx_{1:T}\right]dx_0}}
\begin{aligned}
A
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1})} \right) \rowstrut \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{q(x_t|x_{t-1}, x_0)} \right) && \scriptstyle\text{利用前向马尔可夫性} \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{\frac{q(x_{t-1},x_t, x_0)}{q(x_{t-1},x_0)}} \right) && \scriptstyle\text{利用贝叶斯公式，展开分母 } q(x_t|x_{t-1}, x_0) \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{\frac{q(x_{t-1} | x_t, x_0)q(x_t | x_0)q((x_0)}{q(x_{t-1} | x_0)q(x_0)}} \right)  \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t) \cdot q(x_{t-1}|x_0)}{q(x_{t-1}|x_t, x_0) \cdot q(x_t|x_0)} \right) && \scriptstyle\text{化简繁分数，将 } q(x_{t-1}|x_0) \text{ 翻至分子} \\
&= \sum_{t=2}^T \log \left[ \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \cdot \frac{q(x_{t-1}|x_0)}{q(x_t|x_0)} \right] && \scriptstyle\text{分离为两个分式相乘} \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right) + \sum_{t=2}^T \log \left( \frac{q(x_{t-1}|x_0)}{q(x_t|x_0)} \right) && \scriptstyle\text{对数性质：乘积转求和} \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right) + \log \left( \prod_{t=2}^T \frac{q(x_{t-1}|x_0)}{q(x_t|x_0)} \right) && \scriptstyle\text{求和转连乘} \\
&= \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right) + \log \left( \frac{q(x_1|x_0)}{q(x_T|x_0)} \right) && \scriptstyle\text{分子分母交叉裂项相消}
\end{aligned}
$$






进而：

$$
\def\rowstrut{\vphantom{\left[ \sum_{t=2}^T \log \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right]}}
\begin{aligned}
K 
&= -E_{q(x_{0:T})} \left[ \log p(x_T) + \log\frac{p_\theta(x_0|x_1)}{q(x_1|x_0)} + \sum_{t=2}^T \log\frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} + \log\frac{q(x_1|x_0)}{q(x_T|x_0)} \right] && \scriptstyle\text{代入} \\
&= -E_{q(x_{0:T})} \left[ \log p(x_T) + \log\frac{p(x_0|x_1)}{q(x_T|x_0)} + \sum_{t=2}^T \log\frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right] && \scriptstyle\text{合并第2项和第4项} \\
&= -E_{q(x_{0:T})} \left[ \log \frac{p(x_T)}{q(x_T|x_0)} + \sum_{t=2}^T \log\frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} + \log(p_\theta(x_0|x_1)) \right] && \scriptstyle\text{第1项分母移到第3项中} \\
&= \textcolor{green}{\underbrace{-E_{q(x_{0:T})} \left[ \log \frac{p(x_T)}{q(x_T|x_0)} \vphantom{\sum_{t=2}^T} \right]}_{\textstyle B}} \rowstrut
   \textcolor{green}{\underbrace{-E_{q(x_{0:T})} \left[ \sum_{t=2}^T \log\frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right]}_{\textstyle C}} 
   - E_{q(x_{0:T})} \left[ \log(p_\theta(x_0|x_1)) \right]
\end{aligned}
$$



变形第一项：

$$
\begin{aligned}
B 
&= -E_{q(x_{0:T})} \left[ \log \frac{p(x_T)}{q(x_T|x_0)} \right] = E_{q(x_{0:T})} \left[ \log \frac{q(x_T|x_0)}{p(x_T)} \right] \\[1.5ex]
&= E_{q(x_0)}E_{q(x_T|x_0)} \left[ \log \frac{q(x_T|x_0)}{p(x_T)} \right] &&   \scriptstyle \text{边缘化无关变量} \\[1.5ex]
&= E_{q(x_0)} \bigl[ D_{KL}(q(x_T|x_0) \,\|\, p(x_T)) \bigr] && \scriptstyle \text{代入 KL 散度定义} \\[1.5ex]
&= E_{q(x_T, x_{T-1}, \dots, x_1)}E_{q(x_0)} \bigl[ D_{KL}(q(x_T|x_0) \,\|\, p(x_T)) \bigr] &&  \scriptstyle \text{引入等于 1 的积分} \\[1.5ex]
&= E_{q(x_{0:T})} \bigl[ D_{KL}(q(x_T|x_0) \,\|\, p(x_T)) \bigr] &&  \scriptstyle \text{写回全轨迹期望形式}
\end{aligned}
$$

变形第二项：

$$
\def\rowstrut{\vphantom{\log\left(\frac{p(x_{t-1}|x_t)}{q(x_{t-1}|x_t,x_0)}\right)}}
\begin{aligned}
C
&= -E_{q(x_{0:T})} \left[ \sum_{t=2}^T \log \left( \frac{p_\theta(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right) \right]  \\
&= E_{q(x_{0:T})} \left[ \sum_{t=2}^T \log \left( \frac{q(x_{t-1}|x_t, x_0)}{p_\theta(x_{t-1}|x_t)} \right) \right]    \\
&= E_{q(x_{0:T})} \left[ \log\frac{q(x_1|x_2, x_0)}{p_\theta(x_1|x_2)} \right] + \dots + E_{q(x_{0:T})} \left[ \log\frac{q(x_{T-1}|x_T, x_0)}{p_\theta(x_{T-1}|x_T)} \right]   \\
&= \sum_{t=2}^T E_{q(x_0, x_{t-1}, x_t)} \left[ \log\frac{q(x_{t-1}|x_t, x_0)}{p_\theta(x_{t-1}|x_t)} \right] && \scriptstyle\text{边缘化并改写为求和号} \\
&= \sum_{t=2}^T E_{q(x_0, x_t)} E_{q(x_{t-1}|x_t, x_0)} \left[ \log\frac{q(x_{t-1}|x_t, x_0)}{p_\theta(x_{t-1}|x_t)} \right] && \scriptstyle\text{拆解联合分布} \\
&= \sum_{t=2}^T E_{q(x_0, x_t)} \left[ D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p_\theta(x_{t-1}|x_t)) \right] && \scriptstyle\text{代入 KL 散度定义} \\
&= \sum_{t=2}^T E_{q(x_{0:T})} \left[ D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p_\theta(x_{t-1}|x_t)) \right] && \scriptstyle\text{补全期望变量} \\
&= E_{q(x_{0:T})} \left[ \sum_{t=2}^T D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p_\theta(x_{t-1}|x_t)) \right]
\end{aligned}
$$
从而得证：

$$
\def\rowstrut{\vphantom{\left[ \sum_{t=2}^T D_{KL} \right]}}
\begin{aligned}
K 
&= E_{q(x_{0:T})} \left[ D_{KL}(q(x_T|x_0) \,\|\, p(x_T)) \right] \rowstrut 
 + E_{q(x_{0:T})} \left[ \sum_{t=2}^T D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p_\theta(x_{t-1}|x_t)) \right] \rowstrut
 + E_{q(x_{0:T})} \left[ -\log_\theta(p(x_0|x_1)) \right] \\[2ex]
&= \mathbb{E}_{q(x_{0:T})} \bigg[ 
\underbrace{D_{\mathrm{KL}}(q(\mathbf{x}_T|\mathbf{x}_0) \,\|\, p(\mathbf{x}_T)) \vphantom{\sum_{t>1}}}_{\textstyle L_T} 
+ \underbrace{\sum_{t>1} D_{\mathrm{KL}}(q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0) \,\|\, p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t))}_{\textstyle L_{t-1}} 
- \underbrace{\log p_\theta(\mathbf{x}_0|\mathbf{x}_1) \vphantom{\sum_{t>1}}}_{\textstyle L_0} 
\bigg]
\end{aligned}
$$







## 4、推导后验分布闭式解
$$
\begin{align*}
q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0) &= \frac{q(\mathbf{x}_t|\mathbf{x}_{t-1}, \mathbf{x}_0)q(\mathbf{x}_{t-1}|\mathbf{x}_0)}{q(\mathbf{x}_t|\mathbf{x}_0)} && \scriptstyle\text{贝叶斯定理} \\
&\propto q(\mathbf{x}_t|\mathbf{x}_{t-1})q(\mathbf{x}_{t-1}|\mathbf{x}_0) && \scriptstyle\text{马尔可夫性质、分母与}x_{t-1}\text{无关} \\
&\propto \exp\left(-\frac{\|\mathbf{x}_t - \sqrt{\alpha_t}\mathbf{x}_{t-1}\|^2}{2\beta_t}\right) \exp\left(-\frac{\|\mathbf{x}_{t-1} - \sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0\|^2}{2(1-\bar{\alpha}_{t-1})}\right) && \scriptstyle\text{代入高斯分布概率密度} \\
&= \exp\left(-\frac{1}{2}\left[\frac{(\mathbf{x}_t - \sqrt{\alpha_t}\mathbf{x}_{t-1})^2}{\beta_t} + \frac{(\mathbf{x}_{t-1} - \sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0)^2}{1-\bar{\alpha}_{t-1}}\right]\right) && \scriptstyle\text{指数相加} \\
&= \exp\left(-\frac{1}{2}\left[\left(\frac{\alpha_t}{\beta_t} + \frac{1}{1-\bar{\alpha}_{t-1}}\right)\mathbf{x}_{t-1}^2 - 2\left(\frac{\sqrt{\alpha_t}\mathbf{x}_t}{\beta_t} + \frac{\sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0}{1-\bar{\alpha}_{t-1}}\right)\mathbf{x}_{t-1} + C(\mathbf{x}_t, \mathbf{x}_0)\right]\right) && \scriptstyle\text{展开平方项，按 } \mathbf{x}_{t-1} \text{ 合并同类项} \\
&\propto \exp\left(-\frac{1}{2\tilde{\beta}_t}\|\mathbf{x}_{t-1} - \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0)\|^2\right) && \scriptstyle\text{配凑为高斯分布标准形式}
\end{align*}
$$

方差：

$$
\begin{align*}
\frac{1}{\tilde{\beta}_t} &= \frac{\alpha_t}{\beta_t} + \frac{1}{1-\bar{\alpha}_{t-1}} && \scriptstyle\text{二次项系数} \\
&= \frac{\alpha_t(1-\bar{\alpha}_{t-1}) + \beta_t}{\beta_t(1-\bar{\alpha}_{t-1})} && \scriptstyle\text{通分} \\
&= \frac{\alpha_t - \bar{\alpha}_t + 1 - \alpha_t}{\beta_t(1-\bar{\alpha}_{t-1})} && \scriptstyle\text{代入 } \bar{\alpha}_t = \bar{\alpha}_{t-1}\alpha_t \text{ 及 } \beta_t = 1-\alpha_t \\
&= \frac{1-\bar{\alpha}_t}{\beta_t(1-\bar{\alpha}_{t-1})} && \scriptstyle\text{化简分子} \\
\Rightarrow \tilde{\beta}_t &= \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t && \scriptstyle\text{取倒数得到后验方差}
\end{align*}
$$

均值：

$$
\begin{align*}
\frac{\tilde{\boldsymbol{\mu}}_t}{\tilde{\beta}_t} &= \frac{\sqrt{\alpha_t}\mathbf{x}_t}{\beta_t} + \frac{\sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0}{1-\bar{\alpha}_{t-1}} && \scriptstyle\text{一次项系数} \\
\Rightarrow \tilde{\boldsymbol{\mu}}_t &= \tilde{\beta}_t\left(\frac{\sqrt{\alpha_t}\mathbf{x}_t}{\beta_t} + \frac{\sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0}{1-\bar{\alpha}_{t-1}}\right) && \scriptstyle\text{移项求均值} \\
&= \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t \cdot \frac{\sqrt{\alpha_t}\mathbf{x}_t}{\beta_t} + \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t \cdot \frac{\sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0}{1-\bar{\alpha}_{t-1}} && \scriptstyle\text{代入 } \tilde{\beta}_t \\
&= \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1-\bar{\alpha}_t}\mathbf{x}_0 && \scriptstyle\text{化简得到最终结果}
\end{align*}
$$



## 5、推导$L_{t-1}$
根据概率论，两个多元高斯分布$\mathcal{N}(\boldsymbol{\mu}_1, \Sigma)$、$\mathcal{N}(\boldsymbol{\mu}_2, \Sigma)$的KL散度计算公式如下：

$$
D_{KL} = \frac{1}{2} \left[ \underbrace{(\boldsymbol{\mu}_p - \boldsymbol{\mu}_q)^T \Sigma_p^{-1} (\boldsymbol{\mu}_p - \boldsymbol{\mu}_q)}_{\scriptstyle\text{均值差异项}} + \underbrace{\text{tr}(\Sigma_p^{-1} \Sigma_q)}_{\scriptstyle\text{迹(Trace)项}} - \underbrace{d}_{\scriptstyle\text{维度}} + \underbrace{\ln \frac{\det \Sigma_p}{\det \Sigma_q}}_{\scriptstyle\text{行列式项}} \right]
$$

- 真实分布$q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0)$：均值为$\tilde{\boldsymbol{\mu}}_t$，方差为$\Sigma_q$（文中为$\tilde{\beta}_t$）；
- 预测分布$p_\theta(x_{t-1}|x_t)$：均值为$\boldsymbol{\mu}_\theta$，方差为$\Sigma_p$；

考虑论文提到的两种预测分布方差$\beta_t$、$\tilde{\beta}_t$，采用前者，则$D_{KL}$中的后三项与$\theta$无关，记为C。进而，有：
$$
\begin{align*}
D_{KL} 
&= \frac{1}{2} (\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2)^T \Sigma^{-1} (\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2) + C\\
\Rightarrow 
D_{KL}
&= \frac{1}{2} (\tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta)^T (\sigma_t^2\mathbf{I})^{-1} (\tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta) +C && \scriptstyle\text{代入 }\boldsymbol{\mu}_1, \boldsymbol{\mu}_2, \Sigma\\
&= \frac{1}{2\sigma_t^2} (\tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta)^T (\tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta) +C&& \scriptstyle\text{化简单位矩阵的逆} \\
&= \frac{1}{2\sigma_t^2} \|\tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta\|^2 + C&& \scriptstyle\text{转为 L2 范数平方}  \\

\Rightarrow
L_{t-1} 
&= \sum_{t>1} D_{\mathrm{KL}}(q(\mathbf{x}_{t-1}|\mathbf{x}_t, \mathbf{x}_0) \,\|\, p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t)) +C \\
&= \mathbb{E}_{\mathbf{x}_0 \sim q(\mathbf{x}_0), \mathbf{x}_t \sim q(\mathbf{x}_t|\mathbf{x}_0)} \left[ \frac{1}{2\sigma_t^2} \| \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \|^2 \right] + C
\end{align*}
$$



## 6、推导损失函数重参数化
$$
\begin{align*}
L_{t-1} &= \mathbb{E}_q \left[ \frac{1}{2\sigma_t^2} \left\| \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \right\|^2 \right] + C \\
&\Rightarrow \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{1}{2\sigma_t^2} \left\| \tilde{\boldsymbol{\mu}}_t \left( \mathbf{x}_t, \frac{1}{\sqrt{\bar{\alpha}_t}}(\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}) \right) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \right\|^2 \right] && \scriptstyle\text{代入 } \mathbf{x}_0 \text{ 与 } \mathbf{x}_t \text{ 的关系}, \mathbf{x}_0 = \frac{1}{\sqrt{\bar{\alpha}_t}} (\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}) \\
&= \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{1}{2\sigma_t^2} \left\| \left( \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t} \cdot \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}}{\sqrt{\bar{\alpha}_t}} + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\mathbf{x}_t \right) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \right\|^2 \right] && \scriptstyle\text{代入 } \mathbf{x}_0 \text{ 到后验分布均值} \\
&= \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{1}{2\sigma_t^2} \left\| \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon} \right) - \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) \right\|^2 \right] && \scriptstyle\text{合并 } \mathbf{x}_t \text{ 项，化简 } \tilde{\boldsymbol{\mu}}_t \\
\Rightarrow L_{t-1} - C &= \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{1}{2\sigma_t^2} \left\| \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon} \right) - \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta \right) \right\|^2 \right] 
&& \scriptstyle \text{人为定义重参数化目标} \boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right) \text{，并将其代入 } L_{t-1} \\
&= \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{1}{2\sigma_t^2} \left\| \frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1 - \bar{\alpha}_t}} (\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta) \right\|^2 \right] && \scriptstyle\text{提取公因式并相减抵消 } \mathbf{x}_t \\
&= \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \frac{\beta_t^2}{2\sigma_t^2\alpha_t(1 - \bar{\alpha}_t)} \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, t) \right\|^2 \right] + C 
\end{align*}
$$