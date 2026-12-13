# CLARA — Commercial Training Pipeline

> **Status:** design + audit. This document specifies how to train a *shippable*
> model for CLARA, with commercial-safe data and licences. It does **not**
> describe the model in `models/model.bin`: that file is untrained random
> weights generated at configure time (`python/tools/export_mamba_weights.py
> --seed 42`) and exists so the C++ tests have something to load. Nothing in
> this repository has been trained on any dataset yet.

**Engine that actually ships today** (`src/core/MambaConfig.h`, 1,662,384
parameters, flat-binary weight format V2, R=4 time-domain):

| | |
|---|---|
| `d_model` / `d_inner` | 128 / 256 |
| `n_layers` | 6 |
| `nheads` × `headdim` | 4 × 64 |
| `d_state` | 32 |
| MIMO rank | 4 (sub / bass / mids / highs) |
| Conditioning | `COND_DIM` 128, FiLM on `in_proj` and `dt` |
| RoPE | 16 angles on B and C |
| Step | trapezoidal (bilinear) |
| Latency | **0 samples** — `clap_latency_get()` returns 0 (`src/clap/MambaClapPlugin.cpp:206`); the engine is causal and has no conv1d |
| Cost | ~0.19–0.21 ms/sample, ~1,000 % of one core per 48 kHz **mono** stream; **not real time** (`README.md`, `docs/TODO.md` P1) |

Two consequences for the training pipeline:

- a 1.66 M-parameter model at ~0.2 ms/sample cannot run in real time on one
  core. Either the model shrinks (roughly 20× for stereo, per `docs/TODO.md`)
  or the product is an offline/ARA renderer first. Decide before spending GPU
  hours;
- the weight exporter and the C++ loader are pinned to the **V2 layout with
  `d_model=128`, `d_state=32`, 4 heads, rank 4, 6 layers**. `validate_export.py`
  rejects anything else. Any architecture change is a format change and has to
  touch both sides together (`python/tools/export_mamba_weights.py` ↔
  `src/core/WeightLoader.cpp`).

---

## 1. Model architecture — the 72K alternative

The earlier draft of this document described a separate, much smaller
architecture. It is a reasonable target *if* the product needs real-time CPU,
but it is **not** what the engine runs today, and `MambaLayerRTNeural.h` does
not implement it faithfully (see §7).

| Parameter | Value | Description |
|---|---|---|
| `d_model` | 64 | Embedding dimension — 64-wide vector per sample per layer |
| `n_layers` | 4 | Stacked Mamba SSM layers |
| `d_state` | 16 | SSM state dimension per channel |
| `conv_width` | 4 | Causal depthwise convolution kernel width |
| `dt_rank` | 16 | Discretization projection rank |

### Parameter count: ~72K (71,680 base + 128 LayerNorm + optional FiLM)

| Component | Params | Notes |
|---|---|---|
| InputProjection | 128 | `Linear(1, 64)` with bias |
| Per MambaLayer (×4) | 17,856 | `in_proj` (8,192) + `conv1d` (320) + `log_A_real` (1,024) + `D` (64) + `x_proj` (3,072) + `dt_proj` (1,088) + `out_proj` (4,096) |
| LayerNorm (top-level) | 128 | `LayerNorm(64)` weight + bias |
| OutputProjection | 128 | `Linear(64, 1)` with bias |
| **Total (unconditioned)** | **71,680** | Target for real-time single-core CPU at 48 kHz |

The parameter arithmetic is internal to this document; nothing in the repo
implements this variant. Porting it means a new `MambaConfig.h` profile, a new
weight format version, and a new export path.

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

"Commercial-safe" means: the licence permits training a model **and** shipping
that model in a paid product, on every clip used. That rules out NC
(NonCommercial), SA (ShareAlike, which would reach the trained weights), ND
(NoDerivatives), research-only / "academic use only" terms, and any corpus of
unknown provenance. Three separate things have to be true for each source:

1. **The corpus licence** allows commercial use.
2. **The per-clip licence** allows commercial use — some corpora are a
   collection of differently-licensed clips, so the set licence is not enough.
3. **The source material** allows commercial use — a corpus compiled from
   copyrighted recordings inherits that restriction.

Everything in table A below satisfies all three. Table B lists the common
choices that *look* open but fail at least one of them; those are the ones to
keep out of the training set.

### Table A — cleared for commercial training

| Dataset | Size | Use | Native SR | Licence | Why it is safe | Keep |
|---|---|---|---|---|---|---|
| **VCTK** (0.92) | ~44 h / 110 speakers | Clean speech | 48 kHz | **CC BY 4.0** | Explicitly permits commercial use; version 0.92 only — earlier releases had other terms | The licence text + citation it requires |
| **Mozilla Common Voice** | 1,000+ h | Diverse speech | 48 kHz | **CC0 1.0** | Public-domain dedication, no conditions at all. Now distributed via Mozilla Data Collective; check the terms of the *platform* you download from | Nothing (no attribution required) |
| **LibriTTS-R** | ~585 h / 2,456 speakers | Clean speech | 24 kHz | **CC BY 4.0** | Derived from LibriVox (US public domain) + Project Gutenberg text, both public domain | Attribution |
| **Slakh2100 (redux)** | ~145 h / 2,100 tracks | Multi-instrument music stems | 44.1 kHz | **CC BY 4.0** | Rendered from **MIDI** (Lakh, CC BY 4.0) with sampled instruments — synthetic audio, no performance rights attached | Attribution for Slakh *and* Lakh MIDI |
| **MUSAN** | ~109 h (60 h speech, 42 h music, 6 h noise) | Noise + music beds for augmentation | 16 kHz | **CC BY 4.0** | Built from CC / US-public-domain material and *explicitly curated for commercial use*; every clip has a LICENSE line recording its source licence | Attribution; keep the per-clip LICENSE files |
| **FSD50K — CC0 + CC BY clips only** | ~90 h after filtering (~30 h speech-free ambience) | Sound events, textures | 44.1 kHz | **CC0 / CC BY 4.0 per clip** | The set licence is CC BY, but each clip carries its own Freesound licence. Filter to CC0 (19,873 clips) and CC BY (23,506 clips); drop CC BY-NC and Sampling+ | Per-clip attribution list (the corpus ships `*_clips_info_FSD50K.json`) |
| **Proprietary / self-recorded pairs** | Unlimited | Amp sim, compression, EQ, saturation, noise reduction | **48 kHz** | **100% yours** | Record or licence the material yourself; run it through your own DSP reference chains | Your own paperwork |

**Naming the trap we hit:** the previous version of this table listed
**WHAM!** and **DEMAND** as "CC BY 4.0 / MIT-like". Neither is:
WHAM! is **CC BY-NC 4.0** (non-commercial) and DEMAND is **CC BY-SA 3.0**
(ShareAlike). Both are excluded, below.

### Table B — excluded, and why

| Dataset | Licence | Fails on |
|---|---|---|
| **WHAM! / WHAMR!** | CC BY-NC 4.0 | NonCommercial: the entire noise set, and the WSJ0 speech it mixes, are NC/proprietary |
| **DEMAND** | CC BY-SA 3.0 (Zenodo metadata now shows CC BY 4.0; the dataset document and DCASE listing say SA 3.0 — treat the stricter reading) | ShareAlike, and ambiguous licensing is a due-diligence red flag on its own |
| **MUSDB18 / MUSDB18-HQ** | CC BY-NC-SA 4.0 | NonCommercial + ShareAlike. Note the repo's older docs (`docs/training/TRAINING.md`, `QUICKSTART.md`) still use it — see §8 |
| **MAESTRO** | CC BY-NC-SA 4.0 | NonCommercial |
| **ESC-50** | CC BY-NC 3.0 | NonCommercial |
| **UrbanSound8K** | CC BY-NC 3.0 | NonCommercial |
| **DNS Challenge (noise/room impulse sets)** | CC BY-SA 4.0 / mixed | ShareAlike, and the mixes vary per release — check the specific pack, do not assume |
| **TUT Acoustic Scenes / Sound Events (2016–2017)** | "Academic use only" (custom EULA) | Research-only terms, not a CC licence at all |
| **FSD50K as a whole set** | CC BY 4.0 set licence, per-clip mixed | ~6,100 CC BY-NC + ~1,800 Sampling+ clips. Legal only *after* filtering |
| **AudioSet / YouTube-sourced audio** | Ontology is CC BY 4.0; the audio is not | The audio segments are YouTube-hosted; no licence grants training or redistribution rights |
| **Anything re-hosted on Hugging Face or Kaggle with a different licence** | varies | Provenance laundering: verify against the original release, never the mirror |

### Commercial-safe licence rules of thumb

- **CC0** — do anything. Best case. (Common Voice.)
- **CC BY** — do anything for a fee, but you must attribute. Attribution
  obligations survive into a shipped product, so keep a per-source record and
  put it in your NOTICE/credits. (VCTK, LibriTTS-R, Slakh, MUSAN, FSD50K-BY.)
- **CC BY-SA** — *avoid.* ShareAlike can be read as reaching the trained model
  or the derived audio; at minimum it forces a legal opinion. Not worth it
  when permissive equivalents exist.
- **CC BY-NC** — *avoid.* This is the most common trap, because the corpora
  are excellent (MUSDB18, WHAM!, ESC-50) and everyone cites them.
- **"Academic/research use only", custom EULAs, unspecified** — *avoid.* An
  unclear licence is worse than a clear no.

### Realistic substitute for "multi-track music"

There is currently **no open corpus of real multitrack song recordings that
permits commercial training** — every one of MUSDB18, MedleyDB, MoisesDB,
DSD100, Cambridge-MT and RWC is NC or unlicensed.

If you need music material, the commercial-safe options are:

- **Slakh2100** — synthetic renders from MIDI (permissive, but not a real
  performance, so it will not teach the model room/mic character);
- **MUSAN** music (42 h, CC BY, real but mixed program material, no stems);
- **self-recorded / licensed multitrack** from a session you own;
- **run a separation model over music you have licensed** to get pseudo-stems.

Anything else should be treated as research-only.

#### Recommended mixes

1. **Denoising / restoration** — VCTK + Common Voice (clean) mixed with MUSAN
   noise at random SNR (−5 to +25 dB). Both sides CC-safe, and the noise side
   is real broadband noise rather than synthetic.
2. **Dynamics / EQ / timbre / creative FX** — Slakh2100 + VCTK + proprietary
   recordings pushed through your own DSP/analogue reference chains at 48 kHz.
3. **General sound events** — FSD50K after the CC0/CC BY filter, for transients
   and texture work.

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

## 7. Deploying trained weights

Two export paths exist in the repo. Only one of them is loadable by the plugin.

### 7.1 The shipping path — `export_mamba_weights.py` → V2 binary

`python/tools/export_mamba_weights.py` writes the flat-binary format the engine
loads (`WeightLoader.cpp`), and `python/tools/validate_export.py` checks it
before CMake embeds it:

- magic `0x4D424D41`, version 2, `d_model=128`, `d_state=32`, 4 heads,
  `headdim=64`, `mimo_rank=4`, `n_layers=6`, `cond_dim=128`;
- reference sha256 `bc10f763…8639e` recorded in `models/ref_meta.txt`;
- anything else is rejected — this is why a new training run cannot silently
  ship a different architecture.

Train a model that matches this layout, or change both sides together.

### 7.2 The experimental path — `MambaLayerRTNeural.h`

`src/core/MambaLayerRTNeural.h` is a standalone header added for real-time
inference experiments, gated behind `-DCLARA_USE_RTNEURAL=ON` (default OFF).
It builds, but it is **not** a drop-in replacement for the engine, and it is
not wired into the plugin or covered by the equivalence test the earlier
version of this document promised. Known divergences:

| | `MambaLayerRTNeural.h` | Engine (`SsmBlock.cpp`) |
|---|---|---|
| Skip term | per-channel `D_[c] * x_c` (line 116) | one weight per head: `sum_h D_proj[h] * sum_d x_h[h][d]`, scaled by `0.01` (line 419) |
| Layout | `d_model=64`, `d_state=16`, 4 layers (template defaults) | 128 / 32 / 6, 4 heads × 64 |
| MIMO | none | rank-4 coupling |
| RoPE | none | 16 angles on B and C |

So "export to `MambaLayerRTNeural`, max abs error < 1e-5" is **not achievable
today** — the two implementations compute different functions. Before that
cross-check means anything, someone has to port the head/MIMO/RoPE structure and
the `0.01`-scaled per-head skip into the header. Until then, treat
`MambaLayerRTNeural.h` as reference material for a future real-time track, not
as the deployment target.

Also note: ADR-001 rejected RTNeural as the production dependency. Adding it
behind a default-OFF option is fine; promoting it would reverse that decision
and needs a new ADR.

---

## 8. Commercial QA & Validation Checklist

### Licence

- [ ] **No NC / SA / ND / research-only data** in the training set — run
      `python python/tools/check_dataset_licence.py`; it reads
      `python/tools/dataset_licences.json` and fails on anything not cleared.
- [ ] **Per-clip filter applied** to FSD50K (CC0 + CC BY only); the corpus
      set licence is not enough.
- [ ] **Attribution file shipped** for every CC BY source actually used
      (VCTK, LibriTTS-R, Slakh2100 + Lakh MIDI, MUSAN, FSD50K). CC BY
      obligations survive into a shipped product.
- [ ] **Provenance checked against the original release**, not a mirror.
- [ ] **Keep records**: dataset version, download date, licence text, and the
      clip list you actually trained on.

### Audio

- [ ] **48 kHz end-to-end** in the model path. Sources are resampled on load
      (VCTK and Common Voice are already 48 kHz; LibriTTS-R is 24 kHz,
      Slakh 44.1 kHz, MUSAN 16 kHz). Keep the native rate in metadata so a
      resampling bug is visible.
- [ ] **Gain preserved**: random gain in (−24, 0) dB applied identically to
      input and target, no per-file peak normalisation.
- [ ] **Silence chunks dropped** at RMS < −60 dBFS.

### Model

- [ ] **Objective metrics**: SI-SDR, PESQ/STOI (speech), THD+N, null test.
- [ ] **`validate_export.py` passes** and the sha256 matches `models/ref_meta.txt`.
- [ ] **C++ equivalence** against the *engine*, not `MambaLayerRTNeural.h`
      (see §7.2). The C++ test suite currently checks the engine's numerics.
- [ ] **Real-time budget**: measured at ~5.5 ms per 512-sample block
      (~0.19 ms/sample, 26× slower than real time on one core for mono —
      see `docs/TODO.md`). Do not claim real-time until this changes.

### Plugin

- [ ] **`clap-validator`** passes: CI runs it and requires 17 passed /
      6 skipped (GUI-only) / 0 failed out of 44 tests.
- [ ] **`pluginval`** passes at strictness 5+.
- [ ] **No audio-thread allocation**: exercised by the ASan/UBSan test job.

---

## 9. Audit trail — what changed and why

This document arrived from PR #6 with a licence table that would not have
survived due diligence. Corrections made when merging it:

| Claim | Was | Is |
|---|---|---|
| WHAM! | "CC BY 4.0 / MIT-like", approved | **CC BY-NC 4.0** — non-commercial, excluded |
| DEMAND | "CC BY 4.0 / MIT-like", approved | **CC BY-SA 3.0** — ShareAlike, excluded |
| FSD50K | "CC BY 4.0 / CC0", approved as-is | per-clip licences: ~6,100 CC BY-NC and ~1,800 Sampling+ must be filtered out first |
| MUSDB18 | "strictly excluded" while `TRAINING.md`, `QUICKSTART.md`, `PER_TRACK_PROCESSOR.md` still use it | documented as research-only in those guides, with a banner pointing here |
| Dataset table | prose only | backed by `python/tools/dataset_licences.json` and enforced by `check_dataset_licence.py` in CI |
| Parameter count | 71,808 | 71,680 for the 72K variant; the shipping engine is 1,662,384 |
| Latency | "4-sample block latency" | **0 samples** — `clap_latency_get()` returns 0 |
| `MambaLayerRTNeural` equivalence | "matches PyTorch within 1e-5" | not achievable — the D-skip term differs from the engine (§7.2) |
| Weight export | implies RTNeural is the deployment target | the V2 binary via `export_mamba_weights.py` is the only loadable path; RTNeural is default-OFF and rejected by ADR-001 |

Research-only sources are still in the repo for reproducibility. They are
marked with `<!-- licence-status: non-commercial -->`; a future CI check could
fail the build if a *commercial* pipeline config ever points at one.
