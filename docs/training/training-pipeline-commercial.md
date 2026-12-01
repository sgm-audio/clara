# Commercial Training Pipeline — CLARA Mamba SSM

> **Status**: Audited & updated for **commercial product readiness** (48 kHz pro-audio standard, commercial-safe datasets only, fixed STFT loss, stateful chunked training).

---

## 1. Model Architecture & ONNX Contract

- **Architecture**: 4-layer Mamba SSM (`d_model=64`, `d_state=16`, `conv_width=4`, `dt_rank=16`), **71,808 parameters**.
- **Target Sample Rate**: **48,000 Hz** (pro-audio / DAW / CLAP standard; matches `<0.1 ms` latency spec of 4 samples).
- **ONNX I/O Contract** (9 inputs → 3 outputs, dynamic `seq_len`):
  - Inputs: `audio_chunk {1, seq_len, 1}`, `conv0..3 {1, 64, 4}`, `ssm0..3 {1, 64, 16}`
  - Outputs: `processed_audio {1, seq_len, 1}`, `new_conv_state {1, 4, 64, 4}`, `new_ssm_state {1, 4, 64, 16}`

---

## 2. Commercial-Safe Training Data

All **Non-Commercial (CC BY-NC-*)** and **ShareAlike (CC BY-SA)** datasets (MUSDB18, MAESTRO, ESC-50, UrbanSound8K, DNS Challenge SA subsets) are **excluded**.

### Approved Commercial-Safe Datasets

| Dataset | Size | Use Case | Sample Rate | License |
|---------|------|----------|-------------|---------|
| **VCTK** | ~44 hours | Clean multi-speaker speech | 48 kHz | **CC BY 4.0** |
| **LibriTTS-R** | ~585 hours | Clean speech | 24 kHz (upsample/use for speech) | **CC BY 4.0** |
| **Mozilla Common Voice** | 1,000+ hours | Diverse speech | 48 kHz | **CC0 1.0 (Public Domain)** |
| **Slakh2100** | ~145 hours | Multi-track music stems | 44.1 kHz | **CC BY 4.0** |
| **WHAM! / DEMAND** | ~100+ hours | Noise sources for synthetic denoising | 48 kHz | **CC BY 4.0 / MIT-like** |
| **FSD50K (filtered)** | ~100 hours | General sound events (filter to CC0 / CC BY 4.0 only) | 44.1 kHz | **CC BY 4.0 / CC0** |
| **Proprietary / Synthetic DSP Pairs** | Unlimited | Amp sim, compression, EQ, creative FX | **48 kHz** | **100% Proprietary** |

### Recommended Commercial Strategy
1. **Denoising / Restoration**: Mix **VCTK** or **Common Voice** (clean) with **DEMAND / WHAM!** (noise) at random SNRs (`-5` to `+25 dB`).
2. **Dynamics / EQ / Timbre / Creative FX**: Run **Slakh2100** + **VCTK** + **Proprietary recordings** through your own DSP/analog/plugin reference chains at **48 kHz**.

### Data Preparation Rules
- **Sample rate**: Resample all audio to **48,000 Hz** mono.
- **No per-file peak normalization** for dynamics/amp tasks (preserves level-dependent behavior). Instead, apply **random gain augmentation** (`-24 dB` to `0 dB`) identically to `(input, target)` pairs.
- **Silence filtering**: Drop chunks with RMS `< -60 dBFS` to prevent wasted compute and spectral loss instability.
- **Chunk length**: **8,192 samples** (~170 ms at 48 kHz) or **16,384 samples** (~341 ms) — avoids unrolling 88,200-step autograd graphs.
- **File-level split**: 80% train / 10% val / 10% test at the **file/speaker/track level** to prevent data leakage.

---

## 3. Loss Functions (Fixed)

The original `MultiResolutionSTFTLoss` referenced an undefined `self.window` string. Below is the fixed implementation using registered Hann window buffers and **spectral convergence + log-magnitude L1**:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes=(512, 1024, 2048),
        hop_sizes=(128, 256, 512),
        win_lengths=(512, 1024, 2048),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, win_len in enumerate(win_lengths):
            self.register_buffer(f"window_{i}", torch.hann_window(win_len))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_1d = pred.squeeze(-1)
        target_1d = target.squeeze(-1)
        loss = 0.0
        eps = 1e-7

        for i, (n_fft, hop, win_len) in enumerate(
            zip(self.fft_sizes, self.hop_sizes, self.win_lengths)
        ):
            window = getattr(self, f"window_{i}")
            p_spec = torch.stft(
                pred_1d, n_fft, hop, win_len, window=window, return_complex=True
            )
            t_spec = torch.stft(
                target_1d, n_fft, hop, win_len, window=window, return_complex=True
            )
            p_mag = p_spec.abs() + eps
            t_mag = t_spec.abs() + eps

            # Spectral convergence + log-magnitude L1
            sc_loss = torch.norm(t_mag - p_mag, p="fro") / (
                torch.norm(t_mag, p="fro") + eps
            )
            log_loss = F.l1_loss(torch.log(p_mag), torch.log(t_mag))
            loss += sc_loss + log_loss

        return loss / len(self.fft_sizes)


class CombinedLoss(nn.Module):
    def __init__(self, alpha: float = 0.85, beta: float = 0.15):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.stft_loss = MultiResolutionSTFTLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * F.l1_loss(pred, target) + self.beta * self.stft_loss(
            pred, target
        )
```

---

## 4. Stateful Training Loop (PyTorch 2.x, bf16)

- **No `GradScaler` with `bfloat16`**: `bfloat16` has the same exponent range as `float32` and does not need loss scaling.
- **Stateful chunked training**: Split longer sequences into consecutive sub-chunks and carry detached `(conv_states, ssm_states)` across sub-chunks so the model learns real-time state continuity.

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    # Carry detached states across sub-chunks (TBPTT)
    pred, new_conv, new_ssm = model(x_chunk, *conv_states, *ssm_states)
    loss = loss_fn(pred, y_chunk)

loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
optimizer.zero_grad(set_to_none=True)

# Detach states for next consecutive chunk
conv_states = tuple(new_conv[:, i].detach() for i in range(4))
ssm_states = tuple(new_ssm[:, i].detach() for i in range(4))
```
