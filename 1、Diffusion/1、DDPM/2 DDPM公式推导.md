1模型估计的分布：$p(x_0)$（ 用来拟合现实中的分布）
现实中的分布：$q(x_0)$（

前向过程：$q(x_{1:T}|x_0)$
$$
\begin{aligned}
q(x_{0:T})                                                                                
&= q(x_{1:T}|x_0) \cdot q(x_0)                                              \\
&= q(x_{2:T}|x_0,x_1) \cdot q(x_1|x_0) \cdot q(x_0)              \\
& \  ...                                                                                   \\
&= q(x_T|x_{0:T-1}) \cdot q(x_{T-1}|x_{0:T-2}) \ ... q(x_2|x_1, x_0) \cdot q(x_1|x_0) \cdot q(x_0)                                               \\ 
&= q(x_T|x_{T-1}) \cdot q(x_{T-1}|x_{T-2}) \ ... \ q(x_2|x_1) \cdot q(x_1|x_0) \cdot q(x_0)            \ \ \ \ \ \ \ \ \ \ \ \ （前向马尔可夫）  \\
&= q(x_0)\prod_{t=1}^{T}q(x_t|x_{t-1})
\end{aligned}
$$
进而，有
$$
\begin{align}
q(x_{0:T}) / q(x_0) &= \prod_{t=1}^{T}q(x_t|x_{t-1})            \nonumber         \\
\Rightarrow \ \ \ \ q(x_{1:T}|x_0) &= \prod_{t=1}^{T}q(x_t|x_{t-1})
\end{align}
$$

逆向（去噪）过程：$p(x_{0:T})$
$$
\begin{align}
p(x_{0:T})                                                                                       \nonumber
&= p(x_{0:T-1}|x_T) \cdot p(x_T)                                                   \nonumber      \\
&= p(x_{0:T-2}|x_{T-1},x_{T}) \cdot p(x_{T-1}|x_T) \cdot p(x_T)      \nonumber      \\
& \ ...                  \nonumber     \\
&= p(x_0|x_{1:T}) \cdot p(x_1|x_{2:T}) \cdot p(x_2|x_{3:T})...p(x_{T-1}|x_T) \cdot p(x_T)                           \nonumber    \\
&= p(x_0|x_1) \cdot p(x_1|x_2) \cdot p(x_2|x_3)...p(x_{T-2}|x_{T-1}) \cdot p(x_{T-1}|x_T) \cdot p(x_T)  \ \ \ （逆向马尔可夫）    \nonumber    \\
&= p(x_T)\prod_{t=1}^{T}p(x_{t-1}|x_{t})
\end{align}
$$
# 损失函数的推导


对估计的分布进行变换以方便建模。根据全概率公式：
$$
\begin{aligned}
p(x_0)                              
&= \int p(x_{0:T})dx_{1:T}                                                               \\
&= \int p(x_{0:T}) \frac{q(x_{1:T} | x_0)}{q(x_{1:T} | x_0)}dx_{1:T}      \\
&= \int q(x_{1:T} | x_0) \frac{p(x_{0:T})}{q(x_{1:T} | x_0)}dx_{1:T}      \\
&= \int q(x_{1:T} | x_0)p(x_T)\prod_{t=1}^{T}\frac{p(x_{t-1}|x_{t})}{q(x_t|x_{t-1})}dx_{1:T}
\end{aligned}
$$
从而损失函数： 

$L=\int q(x_0)logp(x_0)dx_0$ （来自Deep Unsupervised Learning using Nonequilibrium Thermodynamics. 2015，个人理解就是交叉熵）（其中：q(x)为前向过程相关概率函数，即现实世界中的真实数据分布，p(x)为逆向过程相关概率函数，即估计分布）

$=\int q(x_0) \cdot log[\int q(x_{1:T} | x_0)p(x_T) \cdot \prod_{t=1}^{T}\frac{p(x_{t-1}|x_{t})}{q(x_t|x_{t-1})}dx_{1:T}]dx_0$

$\geq \int q(x_{0:T})\cdot log[p(x_T)\frac{p(x_{t-1}|x_{t})}{q(x_t|x_{t-1})}]d(x_{0:T}) = K$ 






# Nice Property

已经假设前向过程中，$X_t \sim \mathcal N(\sqrt{1-\beta_t}X_{t-1},\beta_t\varepsilon)$，即：$q(x_t|x_{t-1})=\sqrt{1-\beta_t}x_{t-1}+\sqrt{\beta_t}\varepsilon$

下面定义：
- $\alpha_t=1-\beta_t$
- $\overline{\alpha}_t=\prod_{s=1}^{t}$

下面证明 $q(x_t|x_0) = $



$$
\begin{aligned}
log \ p_\theta(x_\theta)
&= log \int p_\theta(x_{0:T}) \ dx_{1:T}  \\
&= log \int q(x_{1:T}|x_0) \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \ dx_{1:T}  \\
&= log \ E_{q(x_{1:T}|x_0)}  \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \\
&\ge E_{q(x_{1:T}|x_0)} \ log \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \\
\Rightarrow -log \ p_\theta(x_\theta) & \le E_{q(x_{1:T}|x_0)} \ \big[ -log \frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)} \ \big]
\end{aligned}
$$
下面证明 $q(x_t|x_0) = $
