

下面把 **S型神经元、代价函数、梯度下降算法** 这三个核心概念展开说明，并给出相关公式。内容主要来自你上传的《神经网络与深度学习》第1章，同时结合第3章的部分改进。

---

## 一、S型神经元

### 2. S型函数的定义

S型神经元使用 **S型函数（sigmoid function）**：

\[
\sigma(z) \equiv \frac{1}{1+e^{-z}}
\]

它的图像是一条平滑的“S”形曲线：

- 当 \(z \to +\infty\) 时，\(\sigma(z) \to 1\)
- 当 \(z \to -\infty\) 时，\(\sigma(z) \to 0\)
- 当 \(z=0\) 时，\(\sigma(0)=0.5\)

S型函数的导数有一个非常优美的性质：

\[
\sigma'(z) = \sigma(z)(1-\sigma(z))
\]

这个性质在反向传播和交叉熵代价函数的推导中非常关键。

### 3. S型神经元的输出

一个具有输入 \(x_1,x_2,\ldots\)、权重 \(w_1,w_2,\ldots\)、偏置 \(b\) 的S型神经元，其输出为：

\[
a = \sigma\left(\sum_j w_j x_j + b\right)
\]

更简洁地，令：

\[
z = w \cdot x + b = \sum_j w_j x_j + b
\]

则：

\[
a = \sigma(z) = \frac{1}{1+e^{-z}}
\]

其中：

- \(z\) 称为**带权输入**
- \(a\) 称为**激活值**

---

### 4. 为什么S型神经元能学习

关键性质是：权重和偏置的微小变化 \(\Delta w_j\)、\(\Delta b\)，只会引起输出的微小变化 \(\Delta \text{output}\)。

由微积分可得：

\[
\Delta \mathrm{output} \approx \sum_j \frac{\partial \mathrm{output}}{\partial w_j}\Delta w_j
+ \frac{\partial \mathrm{output}}{\partial b}\Delta b
\]

这意味着输出是权重和偏置变化的**线性近似**。因此，我们可以通过逐步调整权重和偏置，让网络输出朝着期望方向缓慢变化，从而实现学习。


## 二、代价函数

### 1. 二次代价函数

为了衡量网络输出与期望输出的差距，定义**二次代价函数**（也叫均方误差）：

\[
C(w,b) \equiv \frac{1}{2n}\sum_x \|y(x)-a\|^2
\]

其中：

- \(n\)：训练样本总数
- \(x\)：一个训练输入
- \(y(x)\)：对应 \(x\) 的期望输出
- \(a\)：网络实际输出
- \(\|v\|\)：向量 \(v\) 的模

代价函数 \(C\) 是非负的：

- 当所有训练样本都满足 \(y(x) \approx a\) 时，\(C \approx 0\)
- 当输出与期望差距很大时，\(C\) 很大

**因此，训练神经网络的目标就是**

\[
\text{找到一组 } w,b \text{，使得 } C(w,b) \text{ 尽可能小}
\]



### 2. 单个训练样本的二次代价

对单个训练样本 \(x\)：

\[
C_x = \frac{1}{2}\|y-a^L\|^2
\]

整个代价函数是它们的平均：

\[
C = \frac{1}{n}\sum_x C_x
\]


## 一、为什么需要反向传播

在第1章中，神经网络通过梯度下降学习：

\[
w_k \to w_k' = w_k - \eta \frac{\partial C}{\partial w_k}
\]

\[
b_l \to b_l' = b_l - \eta \frac{\partial C}{\partial b_l}
\]

但当时留下了一个关键问题：

> 如何计算代价函数 \(C\) 关于每个权重和偏置的偏导数？

如果直接用数值微分：

\[
\frac{\partial C}{\partial w_j} \approx \frac{C(w+\epsilon e_j)-C(w)}{\epsilon}
\]

那么对于有 \(10^6\) 个权重的网络，每计算一个偏导数就要做一次前向传播，总共需要 \(10^6+1\) 次前向传播，代价极大。

反向传播的价值在于：

> 它可以用一次前向传播 + 一次反向传播，同时计算出所有偏导数，总计算量大约只是前向传播的两倍。

这就是反向传播成为神经网络学习核心算法的原因。

---

## 二、矩阵形式的前向传播

为了理解反向传播，先要熟悉用矩阵表示网络。

### 1. 权重、偏置、激活值的记号

- \(w_{jk}^l\)：从第 \(l-1\) 层第 \(k\) 个神经元，到第 \(l\) 层第 \(j\) 个神经元的权重。
- \(b_j^l\)：第 \(l\) 层第 \(j\) 个神经元的偏置。
- \(a_j^l\)：第 \(l\) 层第 \(j\) 个神经元的激活值。

第 \(l\) 层第 \(j\) 个神经元的激活值：

\[
a_j^l = \sigma\left(\sum_k w_{jk}^l a_k^{l-1} + b_j^l\right)
\]

其中 \(\sigma\) 是S型函数。

### 2. 矩阵形式

定义：

- 权重矩阵 \(w^l\)：第 \(j\) 行第 \(k\) 列元素是 \(w_{jk}^l\)
- 偏置向量 \(b^l\)：第 \(j\) 个元素是 \(b_j^l\)
- 激活向量 \(a^l\)：第 \(j\) 个元素是 \(a_j^l\)

则：

\[
a^l = \sigma(w^l a^{l-1} + b^l)
\]

定义**带权输入**：

\[
z^l = w^l a^{l-1} + b^l
\]

于是：

\[
a^l = \sigma(z^l)
\]

这就是前向传播的矩阵形式。

---

## 三、关于代价函数的两个假设

反向传播要求代价函数满足两个假设。

### 假设1：代价函数可以写成每个训练样本代价的平均

\[
C = \frac{1}{n}\sum_x C_x
\]

其中 \(C_x\) 是单个训练样本 \(x\) 的代价。

二次代价函数满足：

\[
C = \frac{1}{2n}\sum_x \|y(x)-a^L(x)\|^2
\]

交叉熵代价函数也满足。

这个假设的意义是：反向传播可以先对单个训练样本计算 \(\partial C_x/\partial w\) 和 \(\partial C_x/\partial b\)，然后对所有样本求平均。

### 假设2：代价可以写成网络输出的函数

\[
C = C(a^L)
\]

例如二次代价：

\[
C = \frac{1}{2}\|y-a^L\|^2
= \frac{1}{2}\sum_j (y_j-a_j^L)^2
\]

它是输出激活值 \(a^L\) 的函数。

---

## 四、Hadamard 乘积

反向传播中常用一种按元素乘积的运算，称为 **Hadamard 乘积**：

\[
(s \odot t)_j = s_j t_j
\]

例如：

\[
\begin{bmatrix}1\\2\end{bmatrix}
\odot
\begin{bmatrix}3\\4\end{bmatrix}
=
\begin{bmatrix}3\\8\end{bmatrix}
\]

它和普通矩阵乘法不同，是逐元素相乘。

---

## 五、误差的定义

定义第 \(l\) 层第 \(j\) 个神经元的误差：

\[
\delta_j^l \equiv \frac{\partial C}{\partial z_j^l}
\]

用向量表示：

\[
\delta^l = \nabla_{z^l} C
\]

直观理解：

- \(\delta_j^l\) 衡量第 \(l\) 层第 \(j\) 个神经元的带权输入 \(z_j^l\) 发生微小变化时，代价函数变化多快。
- 如果 \(\delta_j^l\) 很大，说明这个神经元对代价影响很大，需要大幅调整。
- 如果 \(\delta_j^l\) 接近0，说明这个神经元已经接近最优。

反向传播的目标就是：

1. 计算每一层的误差 \(\delta^l\)
2. 用 \(\delta^l\) 计算 \(\partial C/\partial w_{jk}^l\) 和 \(\partial C/\partial b_j^l\)

---

## 六、反向传播的四个基本方程

这是第2章最核心的内容。

### BP1：输出层误差方程

\[
\delta_j^L = \frac{\partial C}{\partial a_j^L}\sigma'(z_j^L)
\]

矩阵形式：

\[
\delta^L = \nabla_a C \odot \sigma'(z^L)
\]

其中：

- \(\nabla_a C\)：代价函数关于输出激活值的梯度
- \(\sigma'(z^L)\)：输出层激活函数的导数

对于二次代价函数：

\[
\nabla_a C = (a^L - y)
\]

所以：

\[
\delta^L = (a^L - y)\odot \sigma'(z^L)
\]

对于交叉熵代价函数：

\[
\delta^L = a^L - y
\]

---

### BP2：误差反向传播方程

\[
\delta^l = ((w^{l+1})^T \delta^{l+1}) \odot \sigma'(z^l)
\]

矩阵形式：

\[
\delta^l = ((w^{l+1})^T \delta^{l+1}) \odot \sigma'(z^l)
\]

含义：

- 先用下一层的误差 \(\delta^{l+1}\)
- 乘以转置权重矩阵 \((w^{l+1})^T\)
- 再逐元素乘以当前层激活函数导数 \(\sigma'(z^l)\)

这样就把误差从输出层逐层反向传播到前面的层。

---

### BP3：偏置梯度方程

\[
\frac{\partial C}{\partial b_j^l} = \delta_j^l
\]

向量形式：

\[
\frac{\partial C}{\partial b^l} = \delta^l
\]

含义：

> 代价函数关于某个偏置的偏导数，正好等于该神经元的误差。

---

### BP4：权重梯度方程

\[
\frac{\partial C}{\partial w_{jk}^l} = a_k^{l-1}\delta_j^l
\]

更简洁地：

\[
\frac{\partial C}{\partial w} = a_{\text{in}}\delta_{\text{out}}
\]

其中：

- \(a_{\text{in}}\)：输入到该权重的神经元的激活值
- \(\delta_{\text{out}}\)：输出自该权重的神经元的误差

含义：

- 如果输入激活值 \(a_{\text{in}}\) 很小，权重学习会很慢。
- 如果输出神经元误差 \(\delta_{\text{out}}\) 很小，权重学习也会很慢。

---

## 七、四个方程的证明思路

### 1. BP1 的证明

由定义：

\[
\delta_j^L = \frac{\partial C}{\partial z_j^L}
\]

链式法则：

\[
\delta_j^L = \sum_k \frac{\partial C}{\partial a_k^L}
\frac{\partial a_k^L}{\partial z_j^L}
\]

因为 \(a_k^L\) 只依赖于 \(z_k^L\)，当 \(k\neq j\) 时偏导为0，所以：

\[
\delta_j^L = \frac{\partial C}{\partial a_j^L}
\frac{\partial a_j^L}{\partial z_j^L}
= \frac{\partial C}{\partial a_j^L}\sigma'(z_j^L)
\]

这就是 BP1。

### 2. BP2 的证明

由定义：

\[
\delta_j^l = \frac{\partial C}{\partial z_j^l}
\]

链式法则：

\[
\delta_j^l = \sum_k \frac{\partial C}{\partial z_k^{l+1}}
\frac{\partial z_k^{l+1}}{\partial z_j^l}
= \sum_k \delta_k^{l+1}
\frac{\partial z_k^{l+1}}{\partial z_j^l}
\]

而：

\[
z_k^{l+1} = \sum_j w_{kj}^{l+1}a_j^l + b_k^{l+1}
= \sum_j w_{kj}^{l+1}\sigma(z_j^l) + b_k^{l+1}
\]

所以：

\[
\frac{\partial z_k^{l+1}}{\partial z_j^l}
= w_{kj}^{l+1}\sigma'(z_j^l)
\]

代入：

\[
\delta_j^l = \sum_k w_{kj}^{l+1}\delta_k^{l+1}\sigma'(z_j^l)
\]

写成矩阵形式就是 BP2。

### 3. BP3 和 BP4 的证明

由定义：

\[
z_j^l = \sum_k w_{jk}^l a_k^{l-1} + b_j^l
\]

所以：

\[
\frac{\partial z_j^l}{\partial b_j^l} = 1
\]

因此：

\[
\frac{\partial C}{\partial b_j^l}
= \frac{\partial C}{\partial z_j^l}
\frac{\partial z_j^l}{\partial b_j^l}
= \delta_j^l
\]

这就是 BP3。

又因为：

\[
\frac{\partial z_j^l}{\partial w_{jk}^l} = a_k^{l-1}
\]

所以：

\[
\frac{\partial C}{\partial w_{jk}^l}
= \frac{\partial C}{\partial z_j^l}
\frac{\partial z_j^l}{\partial w_{jk}^l}
= \delta_j^l a_k^{l-1}
\]

这就是 BP4。

---

## 八、反向传播算法流程

### 单个训练样本

1. **输入** \(x\)：设置输入层激活值 \(a^1\)
2. **前向传播**：对 \(l=2,3,\ldots,L\)，计算
   \[
   z^l = w^l a^{l-1}+b^l
   \]
   \[
   a^l = \sigma(z^l)
   \]
3. **输出层误差**：
   \[
   \delta^L = \nabla_a C \odot \sigma'(z^L)
   \]
4. **反向传播误差**：对 \(l=L-1,L-2,\ldots,2\)，计算
   \[
   \delta^l = ((w^{l+1})^T\delta^{l+1})\odot \sigma'(z^l)
   \]
5. **输出梯度**：
   \[
   \frac{\partial C}{\partial w_{jk}^l} = a_k^{l-1}\delta_j^l
   \]
   \[
   \frac{\partial C}{\partial b_j^l} = \delta_j^l
   \]

### 小批量随机梯度下降

对一个小批量数据：

1. 对每个训练样本 \(x\)，执行上面的反向传播，得到 \(\delta^{x,l}\)
2. 更新权重和偏置：
   \[
   w^l \to w^l - \frac{\eta}{m}\sum_x \delta^{x,l}(a^{x,l-1})^T
   \]
   \[
   b^l \to b^l - \frac{\eta}{m}\sum_x \delta^{x,l}
   \]

---

## 九、为什么反向传播是快速的

反向传播的快速性体现在：

- 直接数值微分：每个权重都需要一次前向传播，共 \(O(n)\) 次前向传播
- 反向传播：一次前向传播 + 一次反向传播，共 \(O(1)\) 次前向传播量级

因此，反向传播比数值微分快 \(n\) 倍，其中 \(n\) 是权重数量。

1986年，Rumelhart、Hinton 和 Williams 的论文让反向传播被广泛认识，直接推动了神经网络研究的复兴。

---

## 十、反向传播的全局视角

反向传播可以理解为：

> 代价函数关于某个权重的变化率，等于从该权重到输出层的所有路径上局部变化率因子的乘积之和。

对于一条路径 \(a_j^l, a_q^{l+1}, \ldots, a_m^L\)：

\[
\frac{\partial C}{\partial w_{jk}^l}
=
\sum_{\text{所有路径}}
\frac{\partial C}{\partial a_m^L}
\frac{\partial a_m^L}{\partial a_n^{L-1}}
\cdots
\frac{\partial a_q^{l+1}}{\partial a_j^l}
\frac{\partial a_j^l}{\partial w_{jk}^l}
\]

这个公式看起来复杂，但它说明：

- 每个连接都有一个局部变化率因子
- 整条路径的变化率是这些因子的乘积
- 总的梯度是所有路径贡献之和

反向传播就是一种巧妙地计算所有这些路径贡献之和的方法。

---

## 十一、第2章的核心公式总结

| 名称 | 公式 |
|---|---|
| 前向传播 | \(a^l=\sigma(w^l a^{l-1}+b^l)\) |
| 带权输入 | \(z^l=w^l a^{l-1}+b^l\) |
| 误差定义 | \(\delta_j^l=\frac{\partial C}{\partial z_j^l}\) |
| BP1：输出层误差 | \(\delta^L=\nabla_a C\odot\sigma'(z^L)\) |
| BP2：误差反向传播 | \(\delta^l=((w^{l+1})^T\delta^{l+1})\odot\sigma'(z^l)\) |
| BP3：偏置梯度 | \(\frac{\partial C}{\partial b_j^l}=\delta_j^l\) |
| BP4：权重梯度 | \(\frac{\partial C}{\partial w_{jk}^l}=a_k^{l-1}\delta_j^l\) |
| 二次代价输出误差 | \(\delta^L=(a^L-y)\odot\sigma'(z^L)\) |
| 交叉熵输出误差 | \(\delta^L=a^L-y\) |

---

## 十二、总结

第2章的核心逻辑链是：

1. **问题**：梯度下降需要计算 \(\partial C/\partial w\) 和 \(\partial C/\partial b\)，但直接计算太慢。
2. **工具**：定义误差 \(\delta_j^l=\partial C/\partial z_j^l\)。
3. **四个方程**：
   - BP1 计算输出层误差
   - BP2 把误差反向传播到前面层
   - BP3 用误差表示偏置梯度
   - BP4 用误差和激活值表示权重梯度
4. **算法**：一次前向传播 + 一次反向传播，即可计算所有梯度。
5. **意义**：反向传播是神经网络能够高效学习的核心算法，也是深度学习的基础。

### 3. 二次代价函数的梯度

对于输出层神经元 \(j\)：

\[
\frac{\partial C}{\partial a_j^L} = a_j^L - y_j
\]

结合S型函数的导数：

\[
\sigma'(z_j^L) = \sigma(z_j^L)(1-\sigma(z_j^L))
\]

输出层误差为：

\[
\delta_j^L = \frac{\partial C}{\partial a_j^L}\sigma'(z_j^L)
= (a_j^L - y_j)\sigma'(z_j^L)
\]

这就是反向传播的四个基本方程之一。

---

### 4. 二次代价函数的问题：学习缓慢

考虑一个只有一个输入的神经元，目标输出 \(y=0\)，实际输出 \(a=\sigma(z)\)。

二次代价函数为：

\[
C = \frac{(y-a)^2}{2}
\]

对权重和偏置的偏导数为：

\[
\frac{\partial C}{\partial w} = (a-y)\sigma'(z)x = a\sigma'(z)
\]

\[
\frac{\partial C}{\partial b} = (a-y)\sigma'(z) = a\sigma'(z)
\]

当神经元输出接近1时，\(\sigma'(z)\) 非常小，导致梯度很小，学习速度极慢。

这就是**学习缓慢问题**：神经元在明显错误时，反而学得很慢。

---

### 5. 交叉熵代价函数

为了解决二次代价函数的学习缓慢问题，引入**交叉熵代价函数**：

\[
C = -\frac{1}{n}\sum_x \left[ y\ln a + (1-y)\ln(1-a) \right]
\]

其中：

- \(a\) 是神经元输出
- \(y\) 是期望输出

交叉熵的性质：

- 非负：\(C > 0\)
- 当 \(a \approx y\) 时，\(C \approx 0\)

对权重求偏导：

\[
\frac{\partial C}{\partial w_j}
= \frac{1}{n}\sum_x x_j(\sigma(z)-y)
\]

对偏置求偏导：

\[
\frac{\partial C}{\partial b}
= \frac{1}{n}\sum_x (\sigma(z)-y)
\]

可以看到，\(\sigma'(z)\) 被约掉了。因此：

- 误差越大，梯度越大
- 学习速度越快
- 避免了二次代价函数中因 \(\sigma'(z)\) 过小导致的学习缓慢

---

### 6. 多神经元交叉熵

对于多输出神经元网络：

\[
C = -\frac{1}{n}\sum_x \sum_j
\left[
y_j\ln a_j^L + (1-y_j)\ln(1-a_j^L)
\right]
\]

其中 \(a_j^L\) 是输出层第 \(j\) 个神经元的激活值。

---

### 7. 柔性最大值（Softmax）与对数似然代价

另一种输出层设计是 **Softmax 层**：

\[
a_j^L = \frac{e^{z_j^L}}{\sum_k e^{z_k^L}}
\]

它满足：

\[
\sum_j a_j^L = 1,\quad a_j^L > 0
\]

因此输出可以解释为概率分布。

配合**对数似然代价函数**：

\[
C = -\ln a_j^L
\]

其中 \(j\) 是正确分类对应的输出神经元。

其梯度为：

\[
\frac{\partial C}{\partial b_j^L} = a_j^L - y_j
\]

\[
\frac{\partial C}{\partial w_{jk}^L} = a_k^{L-1}(a_j^L - y_j)
\]

同样避免了学习缓慢问题。

---

## 三、梯度下降算法

### 1. 基本思想

梯度下降是一种最小化函数的迭代算法。

假设要最小化函数 \(C(v)\)，其中 \(v = (v_1,v_2,\ldots)\) 是参数向量。

把 \(C\) 想象成一个山谷，梯度下降就像让一个小球沿着最陡的下坡方向滚到谷底。

---

### 2. 梯度的定义

对于多元函数 \(C(v_1,v_2,\ldots,v_m)\)，梯度定义为偏导数向量：

\[
\nabla C \equiv
\left(
\frac{\partial C}{\partial v_1},
\frac{\partial C}{\partial v_2},
\ldots,
\frac{\partial C}{\partial v_m}
\right)^T
\]

---

### 3. 参数变化与代价变化的关系

当参数发生微小变化 \(\Delta v = (\Delta v_1,\ldots,\Delta v_m)^T\) 时：

\[
\Delta C \approx \nabla C \cdot \Delta v
\]

为了让 \(C\) 减小，需要让 \(\Delta C < 0\)。

选择：

\[
\Delta v = -\eta \nabla C
\]

其中 \(\eta > 0\) 是**学习速率**。

则：

\[
\Delta C \approx -\eta \nabla C \cdot \nabla C
= -\eta \|\nabla C\|^2 \le 0
\]

因此 \(C\) 会持续下降。

---

### 4. 梯度下降更新规则

\[
v \to v' = v - \eta \nabla C
\]

对于神经网络中的权重和偏置：

\[
w_k \to w_k' = w_k - \eta \frac{\partial C}{\partial w_k}
\]

\[
b_l \to b_l' = b_l - \eta \frac{\partial C}{\partial b_l}
\]

重复应用这些更新规则，就可以逐步找到使代价函数最小的权重和偏置。

---

### 5. 学习速率 \(\eta\) 的选择

- \(\eta\) 太小：每次更新步长太小，学习非常缓慢
- \(\eta\) 太大：可能越过最小值，导致代价函数震荡甚至发散
- 实践中，\(\eta\) 通常需要根据具体问题调整

---

### 6. 随机梯度下降（SGD）

直接使用全部训练样本计算梯度：

\[
\nabla C = \frac{1}{n}\sum_x \nabla C_x
\]

当 \(n\) 很大时，计算代价非常高。

**随机梯度下降**的做法是：

- 随机选取一个小批量数据 \(X_1,X_2,\ldots,X_m\)
- 用这个小批量估计整体梯度：

\[
\nabla C \approx \frac{1}{m}\sum_{j=1}^m \nabla C_{X_j}
\]

然后更新权重和偏置：

\[
w_k \to w_k' = w_k - \frac{\eta}{m}\sum_j \frac{\partial C_{X_j}}{\partial w_k}
\]

\[
b_l \to b_l' = b_l - \frac{\eta}{m}\sum_j \frac{\partial C_{X_j}}{\partial b_l}
\]

这样每次更新只需要计算一小部分样本，大大加速学习。

---

### 7. 迭代期（Epoch）

- 把所有训练样本都用完一次，称为一个**迭代期**
- 然后重新打乱数据，开始下一个迭代期
- 重复多个迭代期，直到代价函数收敛或验证集性能不再提升

---

### 8. 梯度下降的直观理解

梯度下降可以看作：

1. 计算当前点的梯度 \(\nabla C\)
2. 沿着梯度的反方向移动一小步
3. 重复直到到达谷底

公式：

\[
v \to v' = v - \eta \nabla C
\]

对于神经网络：

\[
w \to w' = w - \eta \frac{\partial C}{\partial w}
\]

\[
b \to b' = b - \eta \frac{\partial C}{\partial b}
\]

---

## 四、三者之间的关系

1. **S型神经元**提供平滑、可微的输出，使得权重和偏置的微小变化只引起输出的微小变化。
2. **代价函数**衡量网络输出与期望输出的差距，是学习的“目标函数”。
3. **梯度下降算法**利用代价函数的梯度，逐步调整权重和偏置，使代价函数最小化。
4. **反向传播算法**则提供了一种高效计算梯度的方法，使得梯度下降在多层网络中可行。

---

## 五、核心公式汇总

| 概念 | 公式 |
|---|---|
| S型函数 | \(\sigma(z)=\frac{1}{1+e^{-z}}\) |
| S型函数导数 | \(\sigma'(z)=\sigma(z)(1-\sigma(z))\) |
| S型神经元输出 | \(a=\sigma(w\cdot x+b)\) |
| 二次代价函数 | \(C=\frac{1}{2n}\sum_x\|y-a\|^2\) |
| 交叉熵代价函数 | \(C=-\frac{1}{n}\sum_x[y\ln a+(1-y)\ln(1-a)]\) |
| 梯度 | \(\nabla C=\left(\frac{\partial C}{\partial v_1},\ldots,\frac{\partial C}{\partial v_m}\right)^T\) |
| 梯度下降更新 | \(v\to v'=v-\eta\nabla C\) |
| 权重更新 | \(w_k\to w_k'=w_k-\eta\frac{\partial C}{\partial w_k}\) |
| 偏置更新 | \(b_l\to b_l'=b_l-\eta\frac{\partial C}{\partial b_l}\) |
| 随机梯度下降 | \(w_k\to w_k'=w_k-\frac{\eta}{m}\sum_j\frac{\partial C_{X_j}}{\partial w_k}\) |
| 输出层误差（二次代价） | \(\delta_j^L=(a_j^L-y_j)\sigma'(z_j^L)\) |
| 输出层误差（交叉熵） | \(\delta_j^L=a_j^L-y_j\) |

---

总结：S型神经元让网络可微、可学习；代价函数定义学习目标；梯度下降提供优化方法；反向传播则高效计算梯度。四者共同构成了神经网络学习的基础。
