# TabDiT
Tabular Diffusion Model: Mathematical Formulation

  Overview

  Input: Noisy data $X_{\text{noisy}} \in \mathbb{R}^{B \times N \times C}$ and timestep $t$
  - $B$ = batch size
  - $N$ = number of rows (samples)
  - $C$ = number of columns (features)

  Output: Predicted noise $\hat{\epsilon} \in \mathbb{R}^{B \times N \times C}$

  ---
  Stage 1: Column Encoder

  Goal: Transform each scalar value into a distribution-aware embedding.

  Step 1.1: Initial Projection

  Reshape input for column-wise processing:
  $$X \in \mathbb{R}^{B \times N \times C} \rightarrow X' \in \mathbb{R}^{B \times C \times N \times 1}$$

  Project each scalar to embedding space:
  $$H^{(0)} = X' W_{\text{in}} + b_{\text{in}}, \quad W_{\text{in}} \in \mathbb{R}^{1 \times D}$$
  $$H^{(0)} \in \mathbb{R}^{B \times C \times N \times D}$$

  Step 1.2: Set Transformer (Induced Self-Attention)

  For each column independently, apply ISAB blocks. Flatten to $\mathbb{R}^{(B \cdot C) \times N \times D}$.

  Inducing points: $I \in \mathbb{R}^{M \times D}$ (learnable, $M \ll N$)

  Stage 1 - Aggregate (inducing points query from inputs):
  $$\tilde{I} = \text{LayerNorm}\left(I + \text{MHA}(Q=I, K=H, V=H)\right)$$

  Stage 2 - Distribute (inputs query from inducing points):
  $$H' = \text{LayerNorm}\left(H + \text{MHA}(Q=H, K=\tilde{I}, V=\tilde{I})\right)$$

  FFN:
  $$H^{(l+1)} = \text{LayerNorm}\left(H' + \text{FFN}(H')\right)$$

  This reduces complexity from $O(N^2)$ to $O(M \cdot N)$.

  Step 1.3: Distribution-Aware Transformation

  After Set Transformer processing:
  $$W_{\text{dist}} = \text{Linear}(H^{(L)}), \quad B_{\text{dist}} = \text{Linear}(H^{(L)})$$

  Apply element-wise transformation:
  $$F = X'{\text{expanded}} \odot W{\text{dist}} + B_{\text{dist}}$$

  Final output:
  $$F = \text{LayerNorm}(F) \in \mathbb{R}^{B \times N \times C \times D}$$

  ---
  Stage 2: Row Encoder (with RoPE)

  Goal: Capture feature interactions within each row, compress to CLS tokens.

  Step 2.1: Prepend CLS Tokens

  Learnable CLS tokens: $\text{CLS} \in \mathbb{R}^{K \times D}$

  Concatenate with features:
  $$\tilde{F} = [\text{CLS}; F] \in \mathbb{R}^{B \times N \times (K+C) \times D}$$

  Step 2.2: RoPE (Rotary Position Encoding)

  For position $p$ and dimension pair $(2i, 2i+1)$:
  $$\theta_i = \frac{1}{10000^{2i/D}}$$

  Rotation matrix for position $p$:
  $$R_p = \begin{pmatrix} \cos(p\theta_0) & -\sin(p\theta_0) & &  \sin(p\theta_0) & \cos(p\theta_0) & &  & & \ddots &  & & & \cos(p\theta_{D/2-1}) & -\sin(p\theta_{D/2-1})  & & & \sin(p\theta_{D/2-1}) & \cos(p\theta_{D/2-1}) \end{pmatrix}$$

  Applied to queries and keys:
  $$\tilde{Q}_p = R_p Q_p, \quad \tilde{K}_p = R_p K_p$$

  Attention scores become position-aware:
  $$\text{Attn}(p, q) = \frac{(R_p Q_p)^T (R_q K_q)}{\sqrt{d_k}} = \frac{Q_p^T R_{q-p} K_q}{\sqrt{d_k}}$$

  Step 2.3: Transformer Blocks

  For each row (flatten $B \times N$ to batch):
  $$\tilde{F}^{(l+1)} = \text{LayerNorm}\left(\tilde{F}^{(l)} + \text{RoPE-MHA}(\tilde{F}^{(l)})\right)$$
  $$\tilde{F}^{(l+1)} = \text{LayerNorm}\left(\tilde{F}^{(l+1)} + \text{FFN}(\tilde{F}^{(l+1)})\right)$$

  Step 2.4: Extract Outputs

  CLS output (for diffusion):
  $$Z_{\text{CLS}} = \tilde{F}[:, :, :K, :] \in \mathbb{R}^{B \times N \times K \times D}$$
  $$Z_{\text{CLS}} \rightarrow \mathbb{R}^{B \times N \times (K \cdot D)} \quad \text{(flatten)}$$

  Skip connection (for decoder):
  $$Z_{\text{skip}} = \tilde{F}[:, :, K:, :] \in \mathbb{R}^{B \times N \times C \times D}$$

  ---
  Stage 3: Diffusion Transformer (DiT-style)

  Goal: Process row representations with timestep conditioning.

  Step 3.1: Timestep Embedding

  Sinusoidal embedding:
  $$\text{PE}(t){2i} = \sin\left(\frac{t}{10000^{2i/D}}\right), \quad \text{PE}(t){2i+1} = \cos\left(\frac{t}{10000^{2i/D}}\right)$$

  MLP projection:
  $$t_{\text{emb}} = \text{MLP}(\text{PE}(t)) \in \mathbb{R}^{B \times D_{\text{ctx}}}$$

  where $D_{\text{ctx}} = K \cdot D$.

  Step 3.2: Adaptive Layer Normalization (adaLN)

  Compute modulation parameters from timestep:
  $$[\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2] = \text{Linear}(\text{SiLU}(t_{\text{emb}}))$$

  Each $\in \mathbb{R}^{B \times D_{\text{ctx}}}$.

  Modulated Self-Attention:
  $$\hat{Z} = \text{LayerNorm}(Z)$$
  $$\hat{Z} = \hat{Z} \odot (1 + \gamma_1) + \beta_1 \quad \text{(scale and shift)}$$
  $$Z = Z + \alpha_1 \odot \text{MHA}(\hat{Z}) \quad \text{(gated residual)}$$

  Modulated FFN:
  $$\hat{Z} = \text{LayerNorm}(Z)$$
  $$\hat{Z} = \hat{Z} \odot (1 + \gamma_2) + \beta_2$$
  $$Z = Z + \alpha_2 \odot \text{FFN}(\hat{Z})$$

  Step 3.3: Final Modulation

  $$[\gamma_f, \beta_f] = \text{Linear}(\text{SiLU}(t_{\text{emb}}))$$
  $$Z_{\text{out}} = \text{LayerNorm}(Z) \odot (1 + \gamma_f) + \beta_f$$

  Output: $Z_{\text{out}} \in \mathbb{R}^{B \times N \times (K \cdot D)}$

  ---
  Stage 4: Decoder (Feature Reconstruction)

  Goal: Reconstruct per-feature noise predictions using cross-attention.

  Step 4.1: Prepare Inputs

  Add feature position embeddings to skip connection:
  $$\tilde{Z}{\text{skip}} = Z{\text{skip}} + P_{\text{feat}}[:C] \in \mathbb{R}^{B \times N \times C \times D}$$

  Reshape context:
  $$Z_{\text{ctx}} = \text{reshape}(Z_{\text{out}}) \in \mathbb{R}^{B \times N \times K \times D}$$

  Step 4.2: Decoder Blocks

  Flatten batch and rows: $(B \cdot N) \times C \times D$ and $(B \cdot N) \times K \times D$.

  Cross-Attention (features query CLS context):
  $$H = \text{LayerNorm}\left(\tilde{Z}{\text{skip}} + \text{MHA}(Q=\tilde{Z}{\text{skip}}, K=Z_{\text{ctx}}, V=Z_{\text{ctx}})\right)$$

  Self-Attention (features attend to each other):
  $$H = \text{LayerNorm}\left(H + \text{MHA}(Q=H, K=H, V=H)\right)$$

  FFN:
  $$H = \text{LayerNorm}\left(H + \text{FFN}(H)\right)$$

  Step 4.3: Output Projection

  $$\hat{\epsilon} = \text{Linear}(\text{LayerNorm}(H)) \in \mathbb{R}^{B \times N \times C \times 1}$$
  $$\hat{\epsilon} = \text{squeeze}(\hat{\epsilon}) \in \mathbb{R}^{B \times N \times C}$$

  ---
  Summary Diagram

  Input X_noisy [B, N, C] + timestep t
           │
           ▼
  ┌─────────────────────────────────────┐
  │  Stage 1: Column Encoder            │
  │  x → Linear → SetTransformer        │
  │  → dist-aware weights/biases        │
  │  Output: F [B, N, C, D]             │
  └─────────────────┬───────────────────┘
                    │
                    ├─────────────────────┐
                    ▼                     │ Z_skip
  ┌─────────────────────────────────┐    │
  │  Stage 2: Row Encoder           │    │
  │  [CLS; F] → RoPE Transformer    │    │
  │  → Extract CLS [B, N, K·D]      │    │
  └─────────────────┬───────────────┘    │
                    │                     │
                    ▼                     │
  ┌─────────────────────────────────┐    │
  │  Stage 3: Diffusion Transformer │    │
  │  + t_emb → adaLN Transformer    │    │
  │  Output: Z_out [B, N, K·D]      │    │
  └─────────────────┬───────────────┘    │
                    │                     │
                    ▼                     ▼
  ┌─────────────────────────────────────────┐
  │  Stage 4: Decoder                       │
  │  Cross-Attn(Q=skip, KV=context)         │
  │  → Self-Attn → FFN → Linear             │
  │  Output: ε_pred [B, N, C]               │
  └─────────────────────────────────────────┘

  ---
  Training Objective

  Standard DDPM loss:
  $$\mathcal{L} = \mathbb{E}{X_0, \epsilon, t}\left[\epsilon - \hat{\epsilon}\theta(X_t, t)^2\right]$$

  where $X_t = \sqrt{\bar{\alpha}_t} X_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$.
