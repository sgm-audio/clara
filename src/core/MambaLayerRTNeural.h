#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace clara {

/**
 * @brief Zero-allocation, real-time C++ Mamba SSM layer compatible with RTNeural's
 *        sample-by-sample / block-based audio-thread execution model.
 *
 * Matches the CLARA Mamba architecture:
 *   in_proj (DModel -> 2*DModel) -> [x_ssm, x_gate]
 *   causal depthwise Conv1d(DModel, kernel=ConvWidth) on x_ssm
 *   SiLU(x_gate) * conv_out
 *   x_proj (DModel -> DtRank + 2*DState) -> [dt_latent, B, C]
 *   dt = softplus(dt_proj(dt_latent))
 *   h = exp(dt * A) * h + (dt * B) * x
 *   y = sum_s(C * h) + D * x
 *   out_proj (DModel -> DModel)
 */
template <typename T = float, std::size_t DModel = 64, std::size_t DState = 16, std::size_t ConvWidth = 4,
          std::size_t DtRank = 16>
class MambaLayerRTNeural {
public:
    static constexpr std::size_t in_size = DModel;
    static constexpr std::size_t out_size = DModel;

    MambaLayerRTNeural() {
        reset();
    }

    void reset() noexcept {
        conv_state_.fill(T(0));
        ssm_state_.fill(T(0));
        conv_pos_ = 0;
    }

    /**
     * @brief Process a single sample vector of size DModel with zero heap allocations.
     */
    inline void forward(const T *input, T *output) noexcept {
        // 1. in_proj: [DModel] -> x_ssm[DModel], x_gate[DModel]
        std::array<T, DModel> x_ssm{};
        std::array<T, DModel> x_gate{};
        for (std::size_t o = 0; o < DModel; ++o) {
            T sum_ssm = T(0);
            T sum_gate = T(0);
            const T *w_ssm = &in_proj_weight_[o * DModel];
            const T *w_gate = &in_proj_weight_[(DModel + o) * DModel];
            for (std::size_t i = 0; i < DModel; ++i) {
                sum_ssm += w_ssm[i] * input[i];
                sum_gate += w_gate[i] * input[i];
            }
            x_ssm[o] = sum_ssm;
            x_gate[o] = sum_gate;
        }

        // 2. Causal depthwise Conv1d + SiLU gate
        std::array<T, DModel> x_gated{};
        for (std::size_t c = 0; c < DModel; ++c) {
            conv_state_[c * ConvWidth + conv_pos_] = x_ssm[c];

            T conv_acc = conv_bias_[c];
            for (std::size_t k = 0; k < ConvWidth; ++k) {
                const std::size_t idx = (conv_pos_ + 1 + k) % ConvWidth;
                conv_acc += conv_weight_[c * ConvWidth + k] * conv_state_[c * ConvWidth + idx];
            }

            // SiLU(x_gate) = x / (1 + exp(-x))
            const T g = x_gate[c];
            const T silu_g = g / (T(1) + std::exp(-g));
            x_gated[c] = conv_acc * silu_g;
        }
        conv_pos_ = (conv_pos_ + 1) % ConvWidth;

        // 3. x_proj: [DModel] -> dt_latent[DtRank], B[DState], C[DState]
        std::array<T, DtRank> dt_latent{};
        std::array<T, DState> B{};
        std::array<T, DState> C{};

        for (std::size_t r = 0; r < DtRank; ++r) {
            T acc = T(0);
            const T *w = &x_proj_weight_[r * DModel];
            for (std::size_t i = 0; i < DModel; ++i)
                acc += w[i] * x_gated[i];
            dt_latent[r] = acc;
        }
        for (std::size_t s = 0; s < DState; ++s) {
            T acc_b = T(0);
            T acc_c = T(0);
            const T *wb = &x_proj_weight_[(DtRank + s) * DModel];
            const T *wc = &x_proj_weight_[(DtRank + DState + s) * DModel];
            for (std::size_t i = 0; i < DModel; ++i) {
                acc_b += wb[i] * x_gated[i];
                acc_c += wc[i] * x_gated[i];
            }
            B[s] = acc_b;
            C[s] = acc_c;
        }

        // 4. dt_proj + softplus + Selective Scan (S6)
        std::array<T, DModel> y_ssm{};
        for (std::size_t c = 0; c < DModel; ++c) {
            T dt_raw = dt_proj_bias_[c];
            const T *w_dt = &dt_proj_weight_[c * DtRank];
            for (std::size_t r = 0; r < DtRank; ++r) {
                dt_raw += w_dt[r] * dt_latent[r];
            }
            // Numerically stable softplus
            const T dt = (dt_raw > T(20)) ? dt_raw : std::log1p(std::exp(dt_raw));

            const T x_c = x_gated[c];
            T y_acc = D_[c] * x_c;
            for (std::size_t s = 0; s < DState; ++s) {
                const std::size_t hs_idx = c * DState + s;
                const T a_neg = -std::exp(log_A_real_[hs_idx]);
                const T dA = std::exp(dt * a_neg);
                const T dB = dt * B[s];
                const T h_new = dA * ssm_state_[hs_idx] + dB * x_c;
                ssm_state_[hs_idx] = h_new;
                y_acc += C[s] * h_new;
            }
            y_ssm[c] = y_acc;
        }

        // 5. out_proj: [DModel] -> [DModel]
        for (std::size_t o = 0; o < DModel; ++o) {
            T acc = T(0);
            const T *w = &out_proj_weight_[o * DModel];
            for (std::size_t i = 0; i < DModel; ++i)
                acc += w[i] * y_ssm[i];
            output[o] = acc;
        }
    }

    // Weight setters (called during model load, off the audio thread)
    void setInProjWeights(const T *w) {
        std::copy_n(w, 2 * DModel * DModel, in_proj_weight_.begin());
    }
    void setConvWeights(const T *w, const T *b) {
        std::copy_n(w, DModel * ConvWidth, conv_weight_.begin());
        std::copy_n(b, DModel, conv_bias_.begin());
    }
    void setXProjWeights(const T *w) {
        std::copy_n(w, (DtRank + 2 * DState) * DModel, x_proj_weight_.begin());
    }
    void setDtProjWeights(const T *w, const T *b) {
        std::copy_n(w, DModel * DtRank, dt_proj_weight_.begin());
        std::copy_n(b, DModel, dt_proj_bias_.begin());
    }
    void setSSMParams(const T *log_A_real, const T *D) {
        std::copy_n(log_A_real, DModel * DState, log_A_real_.begin());
        std::copy_n(D, DModel, D_.begin());
    }
    void setOutProjWeights(const T *w) {
        std::copy_n(w, DModel * DModel, out_proj_weight_.begin());
    }

private:
    // Weights
    std::array<T, 2 * DModel * DModel> in_proj_weight_{};
    std::array<T, DModel * ConvWidth> conv_weight_{};
    std::array<T, DModel> conv_bias_{};
    std::array<T, (DtRank + 2 * DState) * DModel> x_proj_weight_{};
    std::array<T, DModel * DtRank> dt_proj_weight_{};
    std::array<T, DModel> dt_proj_bias_{};
    std::array<T, DModel * DState> log_A_real_{};
    std::array<T, DModel> D_{};
    std::array<T, DModel * DModel> out_proj_weight_{};

    // Persistent states
    std::array<T, DModel * ConvWidth> conv_state_{};
    std::array<T, DModel * DState> ssm_state_{};
    std::size_t conv_pos_{0};
};

} // namespace clara
