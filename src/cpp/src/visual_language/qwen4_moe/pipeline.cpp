// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/visual_language/qwen4_moe_pipeline.hpp"
#include "utils.hpp"
#include "visual_language/processor_config.hpp"
#include "visual_language/qwen4_moe/classes.hpp"
#include "visual_language/vlm_config.hpp"
#include "visual_language/vlm_utils.hpp"

namespace ov::genai {

Qwen4MoePipeline::Qwen4MoePipeline(const std::filesystem::path& models_path,
                                   const std::string& device,
                                   const ov::AnyMap& properties) {
    const auto vlm_config = utils::from_config_json_if_exists<VLMConfig>(models_path, "config.json");
    OPENVINO_ASSERT(vlm_config.model_type == VLMModelType::QWEN4_MOE,
                    "Qwen4MoePipeline needs a model with model_type qwen4_moe in ",
                    (models_path / "config.json").string());

    const auto preprocessor_config_path = models_path / "preprocessor_config.json";
    if (std::filesystem::exists(preprocessor_config_path)) {
        const ProcessorConfig processor_config(preprocessor_config_path);
        m_vision_config.patch_size = processor_config.patch_size;
        m_vision_config.temporal_patch_size = processor_config.temporal_patch_size;
        m_vision_config.merge_size = processor_config.merge_size;
    }

    // VLMPipeline picks the backend and builds every model. The scope only makes the vision encoder compile the
    // vision embeddings model without fused preprocessing, so all else matches VLMPipeline for these arguments.
    // VLMPipeline measures its own load time, which then covers the whole construction.
    vlm_utils::ExternalVisionPreprocessScope external_vision_preprocess;
    m_pipeline = std::make_unique<VLMPipeline>(models_path, device, properties);
}

Qwen4MoePipeline::~Qwen4MoePipeline() = default;

std::vector<ov::Tensor> Qwen4MoePipeline::pack(const std::vector<Qwen4MoeVisionInput>& inputs, bool videos) const {
    std::vector<ov::Tensor> packed;
    packed.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        const char* kind = videos ? "Video " : "Image ";
        OPENVINO_ASSERT(input.pixel_values, kind, i, " has no pixel_values");
        const ov::Shape& shape = input.pixel_values.get_shape();
        OPENVINO_ASSERT(shape.size() == 2 && shape[1] == m_vision_config.patch_dim(),
                        kind,
                        i,
                        " pixel_values must have shape [num_patches, ",
                        m_vision_config.patch_dim(),
                        "] (3 * temporal_patch_size * patch_size^2), got ",
                        shape);
        OPENVINO_ASSERT(videos || input.grid_thw[0] == 1,
                        kind,
                        i,
                        " has grid_t ",
                        input.grid_thw[0],
                        ", an image has grid_t 1");
        OPENVINO_ASSERT(videos || input.metadata.frames_indices.empty(),
                        kind,
                        i,
                        " is an image but has video metadata");
        packed.push_back(qwen4_moe_utils::pack_pixel_values(input.pixel_values, input.grid_thw));
    }
    return packed;
}

std::vector<VideoMetadata> Qwen4MoePipeline::videos_metadata(const std::vector<Qwen4MoeVisionInput>& videos) const {
    std::vector<VideoMetadata> metadata;
    metadata.reserve(videos.size());
    for (const auto& video : videos) {
        metadata.push_back(video.metadata);
    }
    return metadata;
}

VLMDecodedResults Qwen4MoePipeline::generate(const std::string& prompt,
                                             const std::vector<Qwen4MoeVisionInput>& images,
                                             const std::vector<Qwen4MoeVisionInput>& videos,
                                             const GenerationConfig& generation_config,
                                             const StreamerVariant& streamer) {
    return m_pipeline->generate(prompt,
                                pack(images, false),
                                pack(videos, true),
                                {},
                                videos_metadata(videos),
                                generation_config,
                                streamer);
}

VLMDecodedResults Qwen4MoePipeline::generate(const ChatHistory& history,
                                             const std::vector<Qwen4MoeVisionInput>& images,
                                             const std::vector<Qwen4MoeVisionInput>& videos,
                                             const GenerationConfig& generation_config,
                                             const StreamerVariant& streamer) {
    return m_pipeline->generate(history,
                                pack(images, false),
                                pack(videos, true),
                                {},
                                videos_metadata(videos),
                                generation_config,
                                streamer);
}

Tokenizer Qwen4MoePipeline::get_tokenizer() const {
    return m_pipeline->get_tokenizer();
}

GenerationConfig Qwen4MoePipeline::get_generation_config() const {
    return m_pipeline->get_generation_config();
}

void Qwen4MoePipeline::set_generation_config(const GenerationConfig& new_config) {
    m_pipeline->set_generation_config(new_config);
}

Qwen4MoeVisionConfig Qwen4MoePipeline::get_vision_config() const {
    return m_vision_config;
}

}  // namespace ov::genai
