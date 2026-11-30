> 论文：Denoising Diffusion Probabilistic Models

本文介绍生成领域的一种重要范式：扩散模型。该论文并非首次提出扩散模型，但是其算法DDPM是扩散模型被广泛采用的一个奠基之作。

首先定义

$L=\mathbb{E}_{q(x_0)} \log p_\theta(x_0) = \int q(x_0)logp_\theta(x_0)dx_0$ （来自Deep Unsupervised Learning using Nonequilibrium Thermodynamics）

# 一、扩散模型
扩散模型是一种潜变量模型，并不直接对初始数据集分布$p(x_0)$建模，而是通过定义一个前向加噪的马尔可夫链，并对具备马尔可夫链性质反向去噪过程建模，从而构建生成过程中的联合分布。

$$
\begin{align}
p(x_{0:T})  = p(x_T)\prod_{t=1}^{T}p(x_{t-1}|x_{t})
\end{align}
$$
其中：

$$
\begin{aligned}
& x_{0:T} = (x_0, x_1, ..., x_T)
\\
\\
& p(x_T) = N(x_T; 0,I)
\end{aligned}
$$

其中，$x_0$是真实的、清晰的原始数据，$x_1, x_2, ..., x_T$是逐步加噪后的数据。

扩散模型建模

$$
\begin{align}
log \ p_\theta(x_0)
&= log \int p_\theta(x_{0:T}) \ dx_{1:T}                                                                                                                                                 \nonumber   \\
&= log \int q(x_{1:T}|x_0) \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \ dx_{1:T}    && \scriptstyle\text{乘/除前向过程}    \nonumber   \\
&= log \ E_{q(x_{1:T}|x_0)}  \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)}                                                                                             \nonumber   \\
&\ge E_{q(x_{1:T}|x_0)} \ log \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)}                 && \scriptstyle\text{应用Jensen不等式：对于凹函数\(f\)，有 \(f(\mathbb{E}[X]) \ge \mathbb{E}[f(X)]\)}    \nonumber \\
\Rightarrow -log \ p_\theta(x_\theta) & \le E_{q(x_{1:T}|x_0)} \ \big[ -log \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \ \big]
\end{align}
$$





# 附录
## 1、去噪/逆向过程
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


## 2、加噪/前向过程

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


## 3、损失函数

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
&= -E_{q(x_{0:T})} \left[ \sum_{t=2}^T \log \left( \frac{p(x_{t-1}|x_t)}{q(x_{t-1}|x_t, x_0)} \right) \right]  \\
&= E_{q(x_{0:T})} \left[ \sum_{t=2}^T \log \left( \frac{q(x_{t-1}|x_t, x_0)}{p(x_{t-1}|x_t)} \right) \right]    \\
&= E_{q(x_{0:T})} \left[ \log\frac{q(x_1|x_2, x_0)}{p(x_1|x_2)} \right] + \dots + E_{q(x_{0:T})} \left[ \log\frac{q(x_{T-1}|x_T, x_0)}{p(x_{T-1}|x_T)} \right]   \\
&= \sum_{t=2}^T E_{q(x_0, x_{t-1}, x_t)} \left[ \log\frac{q(x_{t-1}|x_t, x_0)}{p(x_{t-1}|x_t)} \right] && \scriptstyle\text{边缘化并改写为求和号} \\
&= \sum_{t=2}^T E_{q(x_0, x_t)} E_{q(x_{t-1}|x_t, x_0)} \left[ \log\frac{q(x_{t-1}|x_t, x_0)}{p(x_{t-1}|x_t)} \right] && \scriptstyle\text{拆解联合分布} \\
&= \sum_{t=2}^T E_{q(x_0, x_t)} \left[ D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p(x_{t-1}|x_t)) \right] && \scriptstyle\text{代入 KL 散度定义} \\
&= \sum_{t=2}^T E_{q(x_{0:T})} \left[ D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p(x_{t-1}|x_t)) \right] && \scriptstyle\text{补全期望变量} \\
&= E_{q(x_{0:T})} \left[ \sum_{t=2}^T D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p(x_{t-1}|x_t)) \right]
\end{aligned}
$$
从而

$$
K = \underbrace{E_{q(x_{0:T})} \left[ D_{KL}(q(x_T|x_0) \,\|\, p(x_T)) \right] \vphantom{\sum_{t=2}^T}}_{\textstyle L_T} 
  + \underbrace{E_{q(x_{0:T})} \left[ \sum_{t=2}^T D_{KL}(q(x_{t-1}|x_t, x_0) \,\|\, p(x_{t-1}|x_t)) \right]}_{\textstyle L_{t-1}} 
  + \underbrace{E_{q(x_{0:T})} \left[ -\log(p(x_0|x_1)) \right] \vphantom{\sum_{t=2}^T}}_{\textstyle L_0}
$$







## 4、

于针对 $E_{q(x_1,x_2)}f(y) = E_{q(x_1)}E_{q(x_2|x_1)}f(y) = E_{q(x_2)}E_{q(x_1|x_2)}f(y)$ 的证明（因为在积分中被积可以写在积分的任意位置，不受自变量的影响，所以以f(y)代替：

$E_{q(x_1,x_2)}f(y)$

$=\int\int q(x_1,x_2)f(y)dx_1dx_2$

$=\int\int q(x_1)q(x_2|x_1)f(y)dx_1dx_2$

$=\int q(x_1)dx_1[\int q(x_2|x_1)f(y)dx_2]$

$=\int q(x_1)[E_{q(x_2|x_1)}f(y)]dx_1$

$=E_{q(x_1)}[E_{q(x_2|x_1)}f(y)]$

$=E_{q(x_1)}E_{q(x_2|x_1)}f(y)$（写为）