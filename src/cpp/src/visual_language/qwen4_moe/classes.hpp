// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <filesystem>

#include "visual_language/qwen4_exp/classes.hpp"

namespace ov::genai {

/// @brief Qwen4-MoE runs the Qwen4-Exp vision tower. Built inside a vlm_utils::ExternalVisionPreprocessScope, it
/// compiles the vision embeddings model without the fused preprocessing and takes Python-preprocessed pixel_values.
class VisionEncoderQwen4Moe : public VisionEncoderQwen4_Exp {
public:
    using VisionEncoderQwen4_Exp::VisionEncoderQwen4_Exp;
};

/// @brief Qwen4-Exp inputs embedder (n-gram embeddings, 4-axis interleaved M-RoPE) that also takes images and
/// videos preprocessed outside GenAI, packed by qwen4_moe_utils::pack_pixel_values().
///
/// Packed and raw u8 inputs may be mixed in one request. Raw inputs go through the Qwen4-Exp path unchanged.
class InputsEmbedderQwen4Moe : public InputsEmbedderQwen4_Exp {
public:
    using InputsEmbedderQwen4_Exp::InputsEmbedderQwen4_Exp;

    std::vector<ov::genai::EncodedImage> encode_images(const std::vector<ov::Tensor>& images) override;

    std::vector<ov::genai::EncodedVideo> encode_videos(const std::vector<ov::Tensor>& videos,
                                                       const std::vector<VideoMetadata>& videos_metadata = {}) override;

private:
    VisionEncoderQwen2VL& pixel_values_encoder();
    void check_spatial_grid(const std::array<size_t, 3>& grid_thw) const;
};

namespace qwen4_moe_utils {

/// @brief Packs the preprocessor output of one image or video so it travels through the VLM backends'
/// image and video lists, which carry only tensors.
///
/// The packed tensor is f32 [grid_t, grid_h, grid_w, patch_dim] and owns a copy of the data: the backends may
/// keep inputs across turns (chat history), past the lifetime of the caller's buffer. The rows keep the
/// processor's order, which is not raster order: only the leading dimensions carry grid_thw.
/// @param pixel_values f32 [grid_t * grid_h * grid_w, patch_dim] as the Hugging Face processor returns it.
/// @param grid_thw {grid_t, grid_h, grid_w} as the Hugging Face processor returns it.
ov::Tensor pack_pixel_values(const ov::Tensor& pixel_values, const std::array<size_t, 3>& grid_thw);

/// @brief True for a tensor made by pack_pixel_values(). Raw images and videos are u8, so they never match.
bool is_packed_pixel_values(const ov::Tensor& tensor);

/// @brief {grid_t, grid_h, grid_w} of a packed tensor.
std::array<size_t, 3> get_packed_grid_thw(const ov::Tensor& packed);

/// @brief A [grid_t * grid_h * grid_w, patch_dim] view of a packed tensor, sharing its memory.
ov::Tensor unpack_pixel_values(const ov::Tensor& packed);

}  // namespace qwen4_moe_utils

}  // namespace ov::genai
