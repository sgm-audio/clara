# Commercial Training Pipeline — CLARA Mamba SSM

> **Commercial-Ready Edition**: 48 kHz pro-audio standard, 100% commercial-safe datasets (CC0 / CC BY 4.0 / Proprietary), `auraloss` + `dasp-pytorch` integration, FiLM parameter conditioning, stateful TBPTT training, and direct C++ / `RTNeural` weight export.

---

## 1. Model Architecture Overview

### Hyperparameters

| Parameter   | Value | Description |
|-------------|-------|-------------|
| `d_model`   | 64    | Embedding dimension — 64-wide vector per sample per layer |
| `n_layers`  | 4     | Stacked Mamba SSM layers |
| `d_state`   | 16    | SSM state dimension per channel |
| `conv_width`| 4     | Causal depthwise convolution kernel width |
| `dt_rank`   | 16    | Discretization projection rank |
| `sample_rate`| 48000| Pro-audio / DAW / CLAP standard (matches `<0.1 ms` latency spec) |

### Parameter Count: ~72K (71,808 base + optional FiLM conditioning)

| Component | Params | Notes |
|-----------|--------|-------|
| InputProjection | 128 | `Linear(1, 64)` with bias |
| Per MambaLayer (×4) | 17,856 | `in_proj` (8,192) + `conv1d` (320) + `log_A_real` (1,024) + `D` (64) + `x_proj` (3,072) + `dt_proj` (1,088) + `out_proj` (4,096) |
| LayerNorm (top-level) | 128 | `LayerNorm(64)` weight + bias |
| OutputProjection | 128 | `Linear(64, 1)` with bias |
| **Total (unconditioned)** | **71,808** | Single-core CPU real-time at 48 kHz |

### FiLM Conditioning for Commercial Plugin Knobs

A commercial plugin needs user-controllable parameters (e.g., *Drive*, *Tone*, *Threshold*, *Denoise Amount*). Add a lightweight **FiLM (Feature-wise Linear Modulation)** MLP that maps normalized knob values `p ∈ [0, 1]^K` to per-layer scale `γ` and shift `β`:

```python
class FiLMConditioner(nn.Module):
    def __init__(self, num_params: int, d_model: int = 64, n_layers: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_params, 64),
            nn.SiLU(),
            nn.Linear(64, n_layers * 2 * d_model),
        )
        self.n_layers = n_layers
        self.d_model = d_model

    def forward(self, params: torch.Tensor):
        # params: [B, num_params] -> returns list of (gamma, beta) per layer
        out = self.net(params).view(-1, self.n_layers, 2, self.d_model)
        return [(out[:, i, 0:1, :], out[:, i, 1:2, :]) for i in range(self.n_layers)]
```

Apply `x = x * (1 + gamma) + beta` after `LayerNorm` or before `in_proj` in each `MambaLayer`.

---

## 2. Commercial-Safe Training Data

All **Non-Commercial (CC BY-NC-*)** and **ShareAlike (CC BY-SA)** datasets (MUSDB18, MAESTRO, ESC-50, UrbanSound8K, DNS Challenge SA subsets) are **strictly excluded**.

### Approved Commercial-Safe Datasets

| Dataset | Size | Use Case | Native SR | License |
|---------|------|----------|-----------|---------|
| **VCTK** | ~44 hours | Clean multi-speaker speech | 48 kHz | **CC BY 4.0** |
| **Mozilla Common Voice** | 1,000+ hours | Diverse speech | 48 kHz | **CC0 1.0 (Public Domain)** |
| **LibriTTS-R** | ~585 hours | Clean speech | 24 kHz | **CC BY 4.0** |
| **Slakh2100** | ~145 hours | Multi-track music stems | 44.1 kHz | **CC BY 4.0** |
| **WHAM! / DEMAND** | ~100+ hours | Noise sources for synthetic denoising | 48 kHz | **CC BY 4.0 / MIT-like** |
| **FSD50K (filtered)** | ~100 hours | General sound events (**filter to CC0 / CC BY 4.0 only**) | 44.1 kHz | **CC BY 4.0 / CC0** |
| **Proprietary / `dasp-pytorch` Pairs** | Unlimited | Amp sim, compression, EQ, saturation | **48 kHz** | **100% Proprietary** |

### Data Preparation Rules (48 kHz)

1. **Resample to 48,000 Hz mono** (never 44.1 kHz).
2. **Preserve Gain Calibration**: Do **not** peak-normalize every file to `-1 dBFS` independently—that destroys threshold-dependent behavior (compression, gating, amp saturation). Instead, apply **random gain augmentation (`-24 dB` to `0 dB`)** identically to `(input, target)` pairs.
3. **Silence Filtering**: Drop chunks with RMS `< -60 dBFS` to prevent wasted compute and `log(0)` instability in spectral losses.
4. **Chunk Length**: Use **8,192 samples** (~170 ms at 48 kHz) or **16,384 samples** (~341 ms). Avoid `88,200`-sample chunks in a Python `for t in range(L)` loop, which unrolls ~352K autograd nodes and OOMs/hangs `torch.compile`.
5. **File-Level Split**: 80% train / 10% val / 10% test at the **file/speaker/track level** to prevent data leakage.

### Pre-processing Script (`preprocess.py`)

```python
import os
import glob
import numpy as np
import soundfile as sf
import torchaudio
import torch

def preprocess_dataset(
    input_dir: str,
    output_dir: str,
    target_sr: int = 48000,
    chunk_samples: int = 16384,
    min_rms_db: float = -60.0,
    val_split: float = 0.1,
    test_split: float = 0.1,
):
    files = sorted(glob.glob(os.path.join(input_dir, "**", "*.wav"), recursive=True))
    rng = np.random.default_rng(42)
    rng.shuffle(files)

    n_val = int(len(files) * val_split)
    n_test = int(len(files) * test_split)
    splits = {
        "val": files[:n_val],
        "test": files[n_val : n_val + n_test],
        "train": files[n_val + n_test :],
    }

    min_rms = 10.0 ** (min_rms_db / 20.0)

    for split, split_files in splits.items():
        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        for fpath in split_files:
            audio, sr = sf.read(fpath, dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)  # mono
            if sr != target_sr:
                t = torch.from_numpy(audio).unsqueeze(0)
                audio = torchaudio.functional.resample(t, sr, target_sr).squeeze(0).numpy()

            base = os.path.splitext(os.path.basename(fpath))[0]
            for idx in range(0, len(audio) - chunk_samples + 1, chunk_samples):
                chunk = audio[idx : idx + chunk_samples]
                rms = np.sqrt(np.mean(chunk ** 2))
                if rms < min_rms:
                    continue
                np.save(os.path.join(split_dir, f"{base}_c{idx}.npy"), chunk.astype(np.float32))
```

---

## 3. Training Infrastructure — RunPod A100 80GB

| Spec | Value | Notes |
|------|-------|-------|
| **GPU** | 1× NVIDIA A100 80GB (SXM) | Native `bfloat16` tensor cores |
| **vCPU / RAM** | 16 vCPU / 120 GB RAM | Cache dataset in `/dev/shm` |
| **Software** | PyTorch 2.x, `auraloss`, `dasp-pytorch`, `torchaudio`, `soundfile`, `tensorboard` | |

---

## 4. Loss Functions (`auraloss`)

Use **`auraloss`** (`Apache 2.0`) instead of custom STFT loops:

```python
import auraloss
import torch.nn as nn
import torch.nn.functional as F

class CommercialAudioLoss(nn.Module):
    def __init__(self, sample_rate: int = 48000):
        super().__init__()
        self.mr_stft = auraloss.freq.MultiResolutionSTFTLoss(
            fft_sizes=[512, 1024, 2048, 4096],
            hop_sizes=[128, 256, 512, 1024],
            win_lengths=[512, 1024, 2048, 4096],
            scale="mel",
            n_bins=128,
            sample_rate=sample_rate,
            perceptual_weighting=True,
        )
        self.si_sdr = auraloss.time.SISDRLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: [B, L, 1] -> auraloss expects [B, C, L]
        p = pred.transpose(1, 2)
        t = target.transpose(1, 2)
        return 0.7 * F.l1_loss(pred, target) + 0.2 * self.mr_stft(p, t) + 0.1 * self.si_sdr(p, t)
```

---

## 5. Stateful Training Loop (PyTorch 2.x, `bfloat16`, TBPTT)

- **No `GradScaler` with `bfloat16`**: `bfloat16` has the same exponent range as `float32`.
- **Stateful TBPTT**: Split each `16,384`-sample chunk into `4 × 4,096` sub-chunks and carry detached `(conv_states, ssm_states)` across sub-chunks so the model learns real-time state continuity.

```python
def train_step(model, x, y, optimizer, loss_fn, sub_len=4096):
    # x, y: [B, 16384, 1]
    B, L, _ = x.shape
    conv_states = tuple(torch.zeros(B, 64, 4, device=x.device) for _ in range(4))
    ssm_states = tuple(torch.zeros(B, 64, 16, device=x.device) for _ in range(4))

    total_loss = 0.0
    for start in range(0, L, sub_len):
        x_sub = x[:, start : start + sub_len, :]
        y_sub = y[:, start : start + sub_len, :]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred, new_conv, new_ssm = model(x_sub, *conv_states, *ssm_states)
            loss = loss_fn(pred, y_sub)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Carry detached states to next sub-chunk
        conv_states = tuple(new_conv[:, i].detach() for i in range(4))
        ssm_states = tuple(new_ssm[:, i].detach() for i in range(4))
        total_loss += loss.item()

    return total_loss / (L // sub_len)
```

---

## 6. RunPod Setup Commands

```bash
tmux new-session -s train
cd /workspace && git clone https://github.com/sgm-audio/clara.git && cd clara
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install auraloss dasp-pytorch soundfile tensorboard numpy

# Cache preprocessed 48 kHz data in RAM
cp -r /workspace/data/processed_48k/ /dev/shm/clara_data/
```

---

## 7. Weight Export to C++ / `RTNeural`

Instead of shipping ONNX Runtime (~20 MB), export trained weights directly to flat float32 binary/JSON for `clara::MambaLayerRTNeural` (`src/core/MambaLayerRTNeural.h`):

- Per layer: `in_proj.weight`, `conv1d.weight`, `conv1d.bias`, `x_proj.weight`, `dt_proj.weight`, `dt_proj.bias`, `log_A_real`, `D`, `out_proj.weight`.
- Verify numerical equivalence between PyTorch `model.forward()` and `MambaLayerRTNeural::forward()` (max abs error `< 1e-5` in `float32`).

---

## 8. Commercial QA & Validation Checklist

- [ ] **0% NC/SA data**: All training data verified CC0, CC BY 4.0, or Proprietary.
- [ ] **48 kHz end-to-end**: No 44.1 kHz / 16 kHz mismatch.
- [ ] **Objective metrics**: SI-SDR, PESQ/STOI (speech), THD+N, null test.
- [ ] **C++ equivalence**: `MambaLayerRTNeural` matches PyTorch within `1e-5`.
- [ ] **Plugin validation**: Passes `clap-validator` and `pluginval` with zero audio-thread allocations.
