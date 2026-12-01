# Mathematical Foundations — TensorLite

## 1. Reverse-Mode Automatic Differentiation (Backpropagation)
Given scalar loss $\mathcal{L} = f(x_1, \dots, x_n)$ represented as a directed acyclic graph (DAG) of elementary operations $v_k = g_k(\text{parents}(v_k))$:
- Forward pass evaluates $v_k$ and stores parent references + local VJP (vector-Jacobian product) closures.
- Backward pass computes a reverse topological ordering of reachable nodes from $\mathcal{L}$ and accumulates adjoints $\bar{v}_i = \frac{\partial \mathcal{L}}{\partial v_i}$ via the multivariable chain rule:
  $$\bar{u} \mathrel{+}= \sum_{v \in \text{children}(u)} \left(\frac{\partial v}{\partial u}\right)^\top \bar{v}$$

## 2. Broadcasting Gradient Un-Reduction
When NumPy broadcasts tensor $A$ of shape $s_A$ to output shape $s_O$, each element of $A$ contributes to multiple elements of $O$. The adjoint $\bar{A}$ sums over all broadcasted axes:
1. Sum across extra leading dimensions (`ndim(grad) - len(s_A)`).
2. Sum with `keepdims=True` across any axis where `s_A[d] == 1` and `s_O[d] > 1`.

## 3. Matrix Multiplication & `im2col` Conv2D
For $Y = A @ B$:
$$\bar{A} = \bar{Y} B^\top, \qquad \bar{B} = A^\top \bar{Y}$$
For 2D Convolution ($N, C_{\text{in}}, H, W$ with kernel $K_h \times K_w$), `im2col` unfolds local receptive fields into matrix $X_{\text{col}} \in \mathbb{R}^{(N H_{\text{out}} W_{\text{out}}) \times (C_{\text{in}} K_h K_w)}$, turning convolution into a single BLAS GEMM:
$$Y_{\text{flat}} = X_{\text{col}} W_{\text{col}}^\top + b$$
Gradients flow back via $\bar{W}_{\text{col}} = \bar{Y}_{\text{flat}}^\top X_{\text{col}}$ and `col2im` scatter-addition for $\bar{X}$.

## 4. Batch Normalization Analytical Backward Pass
For normalized $\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$ and $y_i = \gamma \hat{x}_i + \beta$:
$$\bar{x}_i = \frac{\gamma}{M\sqrt{\sigma^2 + \epsilon}}\left(M \bar{y}_i - \sum_j \bar{y}_j - \hat{x}_i \sum_j \bar{y}_j \hat{x}_j\right)$$

## 5. Log-Sum-Exp Stable Cross-Entropy & Adam
Subtracting $m = \max_c z_c$ prevents overflow in $\log \sum_c e^{z_c - m}$. Adam maintains bias-corrected first and second moments:
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
