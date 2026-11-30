本文介绍生成模型中的一种重要范式：流匹配。
# 一、前置知识
本章介绍前置知识 CNF，包含ODE公式、push-forward公式。首先，定义符号：

| 符号 | 含义 |
| :--- | :--- |
| $x$ | 粒子位置，等价于$\phi_t(x_0)$ |
| $t$ | 时间。范围为 \[0, 1\]，0为开始，1为结束。 |
| $\phi_t(x_0)$ | 流（flow）：定义某时刻粒子位置，即初始位置为 $x_0$ 的粒子，在时刻 $t$ 时所处的位置。 |
| $\phi_t^{-1}(x)$ | 流的逆：粒子在时刻$t$的位置为$x$时，该粒子的初始位置。 |
| $v_t(x)$ | 速度场/向量场（vector field，VF）：定义某时刻位置变化，即初始位置为 $x$ 的粒子，在时刻$t$时的速度（大小和方向）。 |
| $p_t(x)$ | 概率密度路径：时刻 $t$ 时的粒子概率密度。 |
| $p_0(x)、p_1(x)$ | 初始时刻（$t=0$）的粒子概率密度 && 接近真实数据（$t=1$）概率密度 |

## 1、CNF && ODE
CNF（连续归一化流，Continuous Normalizing Flow）是一种对速度场建模的连续时间模型，即$v_\theta(x, t)$，论文中记为$v_t(x)$。CNF通过ODE（常微分方程，Ordinary Differential Equation）定义一个流$\phi_t(x_0)$， ODE如下：

$$
\begin{align}
\frac{d}{dt}\phi_t(x_0) &= v_t(\phi_t(x_0))  
\\  \nonumber
\\  
\phi_0(x_0) &= x_0
\end{align}
$$

等式1：流和速度场的关系。可以理解为，初始位置为$x_0$的粒子在t时刻到达位置$\phi_t(x_0)$后，粒子该位置的速度即是粒子在该位置的位置变化；

等式2：当时刻$t$为$0$、粒子初始位置为$x_0$时，流是粒子的初始位置$x_0$；

基于ODE，当步长足够小、求解器精度足够高时，采用如下的步骤，即可得到一个近似从真实数据分布中采样的数据：

- 从先验分布采样：从标准高斯分布中随机抽取一个纯噪声 $x_0∼N(0,I)$；
- 送入 ODE 求解器：将$x_0$作为初始状态（t=0），利用训练好的神经网络$v_t(x)$作为导数，通过数值积分（如论文使用的 dopri5 自适应求解器，或简单的欧拉法、中点法）沿着时间$t$从0积分到1，求解器输出的最终状态$x_1=\phi_1(x_0)$即是一个近似服从真实数据分布的样本；
## 2、push-forward（前推）公式

$$
\begin{align}
p_t &= [\phi_t]_* p_0   \\ 
 \nonumber  \\  
[\phi_t]_* p_0(x) &= p_0(\phi_t^{-1}(x)) \det \left[ \frac{\partial \phi_t^{-1}}{\partial x}(x) \right]
\end{align}
$$
等式3：前推公式。可以理解为，初始概率密度经过流$\phi_t(x_0)$后的概率密度；

等式4：已知初始时刻粒子的概率密度分布解析式 $p_0(x_0)$、流$\phi_t(x_0)$，给定$t$时刻粒子位置$x$，计算$t$时刻粒子的概率密度分布；

前推公式本质上是概率论中的变量代换定理，不与CNF耦合。具体而言，对于一个可逆映射$T$（上述是$\phi_t(x_0)$）及随机变量$X \sim p_0$，如果$Y=T(X)$，则$Y$的概率密度即是等式4，即体积的伸缩（由雅可比行列式描述）必须被密度补偿，以保证总概率为1。

基于前推公式，CNF即可将一个简单的先验分布（如标准高斯噪声）转化为复杂的数据分布。

> 参考附录中的“1、CFM&&前推公式例子"帮助理解上述公式。

# 二、FM && CFM损失函数

针对传统训练方法（最大似然估计）需要多次模拟求解 ODE，计算量极大，CNF 难以训练，无法用于大规模图像生成的问题，论文提出了流匹配。

## 1、FM

考虑概率密度路径满足：

- t = 0时：$p_0(x_0)$是简单的概率密度，如标准正态分布；
- t = 1时：$p_1(x_0)$接近真实数据概率密度；

流匹配（Flow matching，FM）的目标是通过网络拟合一个边缘速度场，来满足上述要求，损失函数为：

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, p_t(x)} \|v_t(x) - u_t(x)\|^2
$$




## 2、CFM
如果将该损失函数直接用于训练，存在两个问题：

- 无法抽样：因为没有$p_t(x)$的解析式；
- 没有标签：因为没有速度场$u_t(x)$的解析式；

因此，论文进一步提出了条件流匹配损失函数：

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, q(x_1), p_t(x|x_1)} \|v_t(x) - u_t(x | x_1)\|^2
$$
论文证明（引理2）：假设对于所有的$x \in \mathbb{R}^d$和$t \in [0, 1]$，都有$p_t(x) > 0$，那么，在相差一个与$\theta$无关的常数的意义下，$\mathcal{L}_{\mathrm{CFM}}$和$\mathcal{L}_{\mathrm{FM}}$相等，因此$\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)$。

> 证明见附录中的"CFM和FM参数梯度一致性"。
## 3、重参数化
由ODE有：


$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, q(x_1), p(x_0)} \left\| v_t(\psi_t(x_0 | x_1)) - \frac{d}{dt}\psi_t(x_0 | x_1) \right\|^2
$$
> 证明见附录中的"4、重参数化CFM"。
# 三、构造路径
本章介绍如何利用损失函数训练网络。

论文构造仿射路径：

$$
\psi_t(x_0 | x_1) = \sigma_t(x_1)x_0 + \mu_t(x_1)
$$

有：

$$
\begin{align}
u_t(x_0 | x_1) &= \sigma_t'(x_1)x_0 + \mu_t'(x_1) \\
u_t(x | x_1)&= \frac{\sigma'_t(x_1)}{\sigma_t(x_1)} (x - \mu_t(x_1)) + \mu'_t(x_1)  
\end{align}
$$
等式5：通过$x_0$，得到训练标签速度场，用于重参数化CFM损失函数；

等式6：通过$x$，得到训练标签速度场，用于非重参数化CFM损失函数；

实际中，仅用重参数化CFM损失函数训练。

> 证明见附录中的"5、条件速度场计算"‘。



## 1、OT路径
构造仿射路径：

$$
\left\{
\begin{aligned}
\ \mu_t(x_1) &= tx_1\\[2pt]

\sigma_t(x_1) &= 1 - (1 - \sigma_{\min})t  
\end{aligned}
\right.
\
\Rightarrow
\
\psi_t(x_0) = (1 - (1 - \sigma_{\min})t)x_0 + tx_1
$$

基于此，得到条件速度场：

$$
\begin{aligned}
u_t(x_0 | x_1) &= (x_1 - (1 - \sigma_{\min})x_0    \\
u_t(x | x_1) &= \frac{x_1 - (1 - \sigma_{\min})x}{1 - (1 - \sigma_{\min})t}
\end{aligned}
$$




损失函数：

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,q(x_1),p(x_0)} \left\| v_t(\psi_t(x_0 | x_1) ) - \big(x_1 - (1 - \sigma_{\min})x_0\big) \right\|^2
$$





## 2、Diffusion路径（待补充）





# 四、生成



# 五、代码






# 附录
## 1、CFM&&前推公式例子
设定：

- 向量场：$v_t(x)=x$；
- 初始密度：标准正态分布，即$p_0(x) \sim N(0,1)$；



1）解 ODE：

$$
\left\{
\begin{aligned}
\quad\frac{d}{dt}\phi_t(x_0)&=v_t\bigl(\phi_t(x_0)\bigr)\\[2pt]
\\
\phi_0(x_0)&=x_0
\end{aligned}
\right.

\quad
\;\overset{\text{带入 }v_t(x)=x}{\Longrightarrow}\;
\quad

\left\{
\begin{aligned}
\quad \frac{d}{dt}\phi_t(x_0)&=\phi_t(x_0)\\[2pt]
\\
\phi_0(x_0)&=x_0
\end{aligned}
\right.

\quad
\;\Longrightarrow\;
\quad

\phi_t(x_0)=e^{t}x_0
$$

即：$t$ 时刻把整条直线拉伸$e^t$倍。



2）计算变换后的概率密度：

$$
\begin{aligned}
p_t(x)
&= p_0(e^{-t}x)\cdot e^{-t} \\[4pt]
&= \frac{1}{\sqrt{2\pi}}
   \exp\!\left(-\frac{e^{-2t}x^2}{2}\right)\cdot e^{-t} \\[4pt]
&= \frac{1}{\sqrt{2\pi}\,e^t}
   \exp\!\left(-\frac{x^2}{2e^{2t}}\right) \\[4pt]
&= \mathcal{N}(x\mid 0,\;e^{2t}).
\end{aligned}
$$

即：方差为1的标准正态高斯，被流拉伸后变成方差为$e^{2t}$的高斯。


3）数值验证（取 $t=\ln 2$），此时：

- 流：$\phi(x_0)=2x_0$，即空间被拉伸 2 倍；
- 概率密度：$N(x \mid 0, 4)$

验证概率密度和仍为 1：

$$
\int p_t(x) dx \ = \int p_0(e^{-t}x) e^{-t} dx \ \overset{u = e^{-t}x}{=} \ \int p_0(u) du = 1 \quad \checkmark
$$



## 2、连续性方程

连续性方程定义如下：

$$
\frac{d}{dt}p_t(x) + \nabla \cdot(p_t(x)v_t(x)) = 0
$$

其中：

- $p_t(x)$：在时间$t$、位置$x$处的概率密度，可以想象成流体的密度；
- $v_t(x)$：在时间$t$、位置$x$处的向量场，可以想象成流体的速度/流向；
- $p_t(x)v_t(x)$：密度乘以速度，物理上叫“通量”（Flux），表示单位时间内有多少概率质量流过某个点；
- $\frac{d}{dt}p_t(x)$：某一点密度随时间的变化率（局部变化）；
- $\nabla \cdot$：散度（Divergence）。衡量空间中某一点的向量场是“发散”（散度为正），还是“汇聚”（散度为负）；

连续性方程是CNF的数学底座。具体而言，如果$v_t(x)$和$p_t(x)$满足这个连续性方程，那么数学上就能绝对保证：用$v_t(x)$驱动流$ϕ_t$移动初始噪声$p_0$时，$t$时刻的概率分布精确等于期望的$p_t(x)$。

## 3、条件速度场 -> 边缘速度场
1）前置设定与已知条件

条件路径：假设对于每个固定的数据点$x_1$，都存在一个条件概率路径$p_t(x | x_1)$，并且它是由条件向量场$u_t(x | x_1)$生成的。据连续性方程，这满足：

$$
\begin{align}
\frac{\partial}{\partial t} p_t(x | x_1) + \nabla \cdot \big( p_t(x | x_1) u_t(x | x_1) \big) = 0
\end{align}
$$

边缘路径：我们的目标是边缘概率路径$p_t(x)=\int p_t(x|x_1)q(x_1)dx_1p_t(x)$。

待求目标：我们要找一个边缘向量场$u_t(x)$，使得它生成$p_t(x)$。也就是说，它必须满足边缘的连续性方程：

$$
\begin{align}
\frac{\partial}{\partial t} p_t(x) + \nabla \cdot \big( p_t(x) u_t(x) \big) = 0
\end{align}
$$
2）推导

第一步：对边缘密度求时间导数。对$p_t(x)=\int p_t(x | x_1)q(x_1)dx_1p_t(x)$两边对时间$t$求导（假设）：

$$
\begin{align}
\frac{\partial}{\partial t}p_t(x) 
&= \frac{\partial}{\partial t}\int p_t(x | x_1)q(x_1)dx_1 \nonumber \\
&= \int \frac{\partial}{\partial t}p_t(x | x_1)q(x_1)dx_1 && \scriptstyle\text{交换积分与求导顺序} \nonumber \\
&= \int - \nabla \cdot \big( p_t(x | x_1) u_t(x | x_1) \big)q(x_1)dx_1 && \scriptstyle\text{代入条件连续性方程，即等式7} \nonumber \\
&= -\nabla \cdot \left( \int p_t(x | x_1)u_t(x | x_1)q(x_1)dx_1 \right)  && \scriptstyle\text{因为散度算子 ∇⋅ 是关于 x 的，与积分变量 x1 无关} \nonumber \\
&= -\nabla \cdot \left( p_t(x) \int u_t(x | x_1)\frac{p_t(x | x_1)q(x_1)}{p_t(x)}dx_1 \right) && \scriptstyle\text{乘以并除以 } p_t(x) 
\end{align}
$$
对比等式8和等式9，即可得到：


$$
\begin{align}
u_t(x) = \int u_t(x | x_1) \frac{p_t(x | x_1)q(x_1)}{p_t(x)} dx_1
\end{align}
$$


## 3、CFM和FM参数梯度一致性

首先，作后续推导会用到的前置推导。

1）某时刻，概率密度路径，根据全概率公式：

$$
p_t(x) = \int p_t(x | x_1)q(x_1)dx_1
$$
2）FM

$$
\mathcal{L}_{\text{FM}}(\theta) 
= \mathbb{E}_{t, p_t(x)} \|v_t(x) - u_t(x)\|^2 
= \mathbb{E}_{t, p_t(x)}\|v_t(x)\|^2 - 2\mathbb{E}_{t, p_t(x)}\langle v_t(x), u_t(x) \rangle + \mathbb{E}_{t, p_t(x)}\|u_t(x)\|^2 
$$




第一项：
$$
\begin{aligned}
\mathbb{E}_{t,p_t(x)}\|v_t(x)\|^2 &= \int  \|v_t(x)\|^2 p_t(x) dx dt = \int \|v_t(x)\|^2 p_t(x | x_1) q(x_1) dx_1 dx  dt = \mathbb{E}_{t,q(x_1), p_t(x|x_1)}\|v_t(x)\|^2  \\
\end{aligned}
$$



第二项：

$$
\begin{aligned}
\mathbb{E}_{t, p_t(x)} \langle v_t(x), u_t(x) \rangle 
&=  \int \left\langle v_t(x), u_t(x) \right\rangle p_t(x) dx  dt && \scriptstyle  \\
&= \int \left\langle v_t(x), \frac{\int u_t(x | x_1) p_t(x | x_1) q(x_1) dx_1}{p_t(x)} \right\rangle p_t(x) dx  dt && \scriptstyle\text{代入等式10}  \\
&= \int \left\langle v_t(x), \int u_t(x | x_1) p_t(x | x_1) q(x_1) dx_1 \right\rangle dx dt \\
&= \int \langle v_t(x), u_t(x | x_1) \rangle p_t(x | x_1) q(x_1) dx_1 dx dt \\
&= \mathbb{E}_{t, q(x_1), p_t(x | x_1)} \langle v_t(x), u_t(x | x_1) \rangle
\end{aligned}
$$





故引理2得证。
## 4、重参数化CFM
由ODE，即：

$$
\frac{d}{dt}\psi_t(x_0 | x_1) = u_t(\psi_t(x_0 | x_1) \ | \ x_1)
$$

有：


$$
\begin{aligned}
\mathcal{L}_{\text{CFM}}(\theta) 
&= \mathbb{E}_{t, q(x_1), p_t(x|x_1)} \|v_t(x) - u_t(x | x_1)\|^2   \\
&= \mathbb{E}_{t, q(x_1), p(x_0)} \left\| v_\theta(t,\psi_t(x_0 | x_1)) - \frac{d}{dt}\psi_t(x_0 | x_1) \right\|^2
\end{aligned}
$$
## 5、条件速度场计算
$$
\begin{aligned}
\psi_t(x_0 | x_1) &= \sigma_t(x_1)x_0 + \mu_t(x_1)  \\ 
\Rightarrow \quad \frac{d}{dt}\psi_t(x_0 | x_1) &= \sigma_t'(x_1)x_0 + \mu_t'(x_1) && \scriptstyle\text{两边对 } t \text{ 求导}    \\
\Rightarrow \quad u_t(\psi_t(x_0 | x_1) \mid x_1) &= \sigma_t'(x_1)x_0 + \mu_t'(x_1) && \scriptstyle\text{代入 ODE，即 } \frac{d}{dt}\psi_t(x_0 | x_1) = u_t(\psi_t(x_0 | x_1) \ | \ x_1)
\end{aligned}
$$

至此，条件速度场已经能用于重参数化CFM损失函数训练，即给定初始时刻的粒子位置$x_0$。



下面继续推导用于非重参数化CFM损失函数的条件速度场公式，即给定$t$的粒子位置$x$：

首先，令：

$$
 x = \psi_t(x_0 | x_1) \quad \Rightarrow  \ \  x_0 = \psi_t^{-1}(x | x_1) = \frac{x - \mu_t(x_1)}{\sigma_t(x_1)} \nonumber
$$


有：
$$
u_t(x | x_1) = \sigma_t'(x_1) \left( \frac{x - \mu_t(x_1)}{\sigma_t(x_1)} \right) + \mu_t'(x_1) \nonumber \\
u_t(x | x_1) = \frac{\sigma_t'(x_1)}{\sigma_t(x_1)} (x - \mu_t(x_1)) + \mu_t'(x_1) 
$$