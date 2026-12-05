// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/genai/visual_language/video_metadata.hpp"

namespace ov::genai {

/// @brief One image or video, preprocessed by the caller (for example by the Hugging Face Qwen2-VL image
/// processor or Qwen3-VL video processor in Python).
struct OPENVINO_GENAI_EXPORTS Qwen4MoeVisionInput {
    /// @brief f32 [grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size^2]: the processor's
    /// `pixel_values` (image) or `pixel_values_videos` (video) rows for this one input, in processor order.
    ov::Tensor pixel_values;
    /// @brief {grid_t, grid_h, grid_w}: the processor's `image_grid_thw` or `video_grid_thw` row for this input.
    /// grid_t is 1 for an image.
    std::array<size_t, 3> grid_thw{0, 0, 0};
    /// @brief Videos only: fps of the source and the source indices of the sampled frames, from which the
    /// `<t seconds>` frame timestamps of the prompt are computed. Empty frames_indices number the frames 0..N-1,
    /// and fps 0 is read as 24.
    VideoMetadata metadata;
};

/// @brief Static shape parameters of the vision tower, read from preprocessor_config.json. Preprocessed inputs
/// must agree with them.
struct OPENVINO_GENAI_EXPORTS Qwen4MoeVisionConfig {
    size_t patch_size = 16;
    size_t temporal_patch_size = 2;
    size_t merge_size = 2;
    /// @brief Width of a pixel_values row: 3 * temporal_patch_size * patch_size^2.
    size_t patch_dim() const {
        return 3 * temporal_patch_size * patch_size * patch_size;
    }
};

/// @brief Qwen4-MoE (`model_type: qwen4_moe`) generation pipeline that takes images and videos preprocessed
/// outside OpenVINO GenAI.
///
/// The caller resizes, normalizes and patches every image and video (Python: the Hugging Face processors) and
/// passes the resulting pixel_values with their grid_thw. The pipeline runs the rest end to end: prompt
/// placeholder expansion (one `<|vision_start|><|image_pad|><|vision_end|>` or
/// `<|vision_start|><|video_pad|><|vision_end|>` tag per input, in order), tokenization, vision encoding,
/// position interpolation, the vision merger, n-gram embeddings, interleaved M-RoPE position ids, the language
/// model and sampling, including speculative decoding with the exported MTP head.
///
/// The language model, merger, position and n-gram models are built by the same code as VLMPipeline for the
/// same model directory, device and properties: the same attention backend selection (paged attention with
/// continuous batching, or stateful SDPA), the same graph transformations and the same compile properties, on
/// CPU and GPU. The one difference is that the vision embeddings model is compiled as exported, without the
/// image preprocessing VLMPipeline fuses into it, since its input is already preprocessed.
class OPENVINO_GENAI_EXPORTS Qwen4MoePipeline {
public:
    /// @brief Construct the pipeline from an exported Qwen4-MoE model folder.
    /// @param models_path A folder with config.json (`model_type: qwen4_moe`), tokenizer and model IRs.
    /// @param device Inference device. The tokenizer always runs on CPU, and so does the n-gram embeddings model.
    /// @param properties Pipeline and compile properties, exactly as VLMPipeline takes them (scheduler_config,
    /// ATTENTION_BACKEND, draft_model, MODEL_PROPERTIES, CACHE_DIR, ...).
    Qwen4MoePipeline(const std::filesystem::path& models_path,
                     const std::string& device,
                     const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    Qwen4MoePipeline(const std::filesystem::path& models_path, const std::string& device, Properties&&... properties)
        : Qwen4MoePipeline(models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    ~Qwen4MoePipeline();

    /// @brief Generate a response for a prompt with preprocessed images and videos.
    /// @param prompt The prompt. Each image and video is marked by its native tag; tags pair with inputs in order.
    /// Without tags, the inputs are prepended to the prompt. With generation_config.apply_chat_template the
    /// prompt is wrapped as a user message of the model's chat template.
    /// @param images Preprocessed images.
    /// @param videos Preprocessed videos.
    VLMDecodedResults generate(const std::string& prompt,
                               const std::vector<Qwen4MoeVisionInput>& images,
                               const std::vector<Qwen4MoeVisionInput>& videos,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer = std::monostate{});

    /// @brief Generate the next assistant message of a chat history with preprocessed images and videos.
    VLMDecodedResults generate(const ChatHistory& history,
                               const std::vector<Qwen4MoeVisionInput>& images,
                               const std::vector<Qwen4MoeVisionInput>& videos,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer = std::monostate{});

    Tokenizer get_tokenizer() const;
    GenerationConfig get_generation_config() const;
    void set_generation_config(const GenerationConfig& new_config);
    Qwen4MoeVisionConfig get_vision_config() const;

private:
    std::unique_ptr<VLMPipeline> m_pipeline;
    Qwen4MoeVisionConfig m_vision_config;

    std::vector<ov::Tensor> pack(const std::vector<Qwen4MoeVisionInput>& inputs, bool videos) const;
    std::vector<VideoMetadata> videos_metadata(const std::vector<Qwen4MoeVisionInput>& videos) const;
};

}  // namespace ov::genai
