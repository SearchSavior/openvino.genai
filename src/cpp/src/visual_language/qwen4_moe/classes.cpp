// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/qwen4_moe/classes.hpp"

#include <cstring>
#include <numeric>

namespace ov::genai {

namespace qwen4_moe_utils {

ov::Tensor pack_pixel_values(const ov::Tensor& pixel_values, const std::array<size_t, 3>& grid_thw) {
    const auto [grid_t, grid_h, grid_w] = grid_thw;
    OPENVINO_ASSERT(grid_t > 0 && grid_h > 0 && grid_w > 0,
                    "grid_thw must be positive, got [",
                    grid_t,
                    ", ",
                    grid_h,
                    ", ",
                    grid_w,
                    "]");
    OPENVINO_ASSERT(pixel_values.get_element_type() == ov::element::f32,
                    "pixel_values must be f32, got ",
                    pixel_values.get_element_type());
    const ov::Shape& shape = pixel_values.get_shape();
    OPENVINO_ASSERT(shape.size() == 2, "pixel_values must have shape [num_patches, patch_dim], got ", shape);
    OPENVINO_ASSERT(shape[0] == grid_t * grid_h * grid_w,
                    "pixel_values has ",
                    shape[0],
                    " patches but grid_thw [",
                    grid_t,
                    ", ",
                    grid_h,
                    ", ",
                    grid_w,
                    "] needs ",
                    grid_t * grid_h * grid_w);
    ov::Tensor packed(ov::element::f32, {grid_t, grid_h, grid_w, shape[1]});
    // copy_to() needs equal shapes, and a strided source (a numpy slice) must be read element by element.
    ov::Tensor packed_view(ov::element::f32, shape, packed.data());
    pixel_values.copy_to(packed_view);
    return packed;
}

bool is_packed_pixel_values(const ov::Tensor& tensor) {
    return tensor && tensor.get_element_type() == ov::element::f32 && tensor.get_shape().size() == 4;
}

std::array<size_t, 3> get_packed_grid_thw(const ov::Tensor& packed) {
    OPENVINO_ASSERT(is_packed_pixel_values(packed), "Not a packed pixel_values tensor");
    const ov::Shape& shape = packed.get_shape();
    return {shape[0], shape[1], shape[2]};
}

ov::Tensor unpack_pixel_values(const ov::Tensor& packed) {
    const auto [grid_t, grid_h, grid_w] = get_packed_grid_thw(packed);
    // A view: set_tensor() reads it during infer() only, and the packed tensor outlives the call.
    return ov::Tensor(ov::element::f32,
                      {grid_t * grid_h * grid_w, packed.get_shape()[3]},
                      const_cast<void*>(packed.data()));
}

}  // namespace qwen4_moe_utils

VisionEncoderQwen2VL& InputsEmbedderQwen4Moe::pixel_values_encoder() {
    auto* encoder = dynamic_cast<VisionEncoderQwen2VL*>(m_vision_encoder.get());
    OPENVINO_ASSERT(encoder, "Qwen4-MoE expects a Qwen2-VL family vision encoder");
    return *encoder;
}

void InputsEmbedderQwen4Moe::check_spatial_grid(const std::array<size_t, 3>& grid_thw) const {
    const size_t merge_size = m_vision_encoder->get_processor_config().merge_size;
    OPENVINO_ASSERT(grid_thw[1] % merge_size == 0 && grid_thw[2] % merge_size == 0,
                    "grid_thw height and width must be divisible by merge_size ",
                    merge_size,
                    ", got [",
                    grid_thw[0],
                    ", ",
                    grid_thw[1],
                    ", ",
                    grid_thw[2],
                    "]");
}

std::vector<ov::genai::EncodedImage> InputsEmbedderQwen4Moe::encode_images(const std::vector<ov::Tensor>& images) {
    std::vector<EncodedImage> encoded_images;
    encoded_images.reserve(images.size());
    for (const ov::Tensor& image : images) {
        if (!qwen4_moe_utils::is_packed_pixel_values(image)) {
            // A raw u8 image, or a batch of them, takes the regular path.
            auto encoded = InputsEmbedderQwen4_Exp::encode_images({image});
            std::move(encoded.begin(), encoded.end(), std::back_inserter(encoded_images));
            continue;
        }
        const auto grid_thw = qwen4_moe_utils::get_packed_grid_thw(image);
        OPENVINO_ASSERT(grid_thw[0] == 1,
                        "An image has grid_t 1, got ",
                        grid_thw[0],
                        ". Pass multi-frame input as a video.");
        check_spatial_grid(grid_thw);
        EncodedImage encoded;
        encoded.resized_source =
            pixel_values_encoder().encode_pixel_values(qwen4_moe_utils::unpack_pixel_values(image));
        encoded.resized_source_size = ImageSize{grid_thw[1], grid_thw[2]};
        encoded_images.push_back(std::move(encoded));
    }
    return encoded_images;
}

std::vector<ov::genai::EncodedVideo> InputsEmbedderQwen4Moe::encode_videos(
    const std::vector<ov::Tensor>& videos,
    const std::vector<VideoMetadata>& videos_metadata) {
    OPENVINO_ASSERT(videos.size() == videos_metadata.size() || videos_metadata.empty(),
                    "Number of videos and videos metadata must match if metadata provided.");
    // Timestamps pair frames by merge_size, as the Hugging Face Qwen3-VL processor does.
    const size_t frames_per_timestamp = m_vision_encoder->get_processor_config().merge_size;
    std::vector<EncodedVideo> encoded_videos;
    encoded_videos.reserve(videos.size());
    for (size_t i = 0; i < videos.size(); ++i) {
        const ov::Tensor& video = videos[i];
        if (!qwen4_moe_utils::is_packed_pixel_values(video)) {
            std::vector<VideoMetadata> metadata;
            if (!videos_metadata.empty()) {
                metadata.push_back(videos_metadata[i]);
            }
            auto encoded = InputsEmbedderQwen4_Exp::encode_videos({video}, metadata);
            std::move(encoded.begin(), encoded.end(), std::back_inserter(encoded_videos));
            continue;
        }
        const auto grid_thw = qwen4_moe_utils::get_packed_grid_thw(video);
        check_spatial_grid(grid_thw);
        EncodedVideo encoded;
        encoded.metadata = videos_metadata.empty() ? VideoMetadata{} : videos_metadata[i];
        auto& frames_indices = encoded.metadata.frames_indices;
        if (frames_indices.empty()) {
            // The frames were sampled before preprocessing: number them as they came.
            frames_indices.resize(grid_thw[0] * frames_per_timestamp);
            std::iota(frames_indices.begin(), frames_indices.end(), size_t{0});
        }
        OPENVINO_ASSERT((frames_indices.size() + frames_per_timestamp - 1) / frames_per_timestamp == grid_thw[0],
                        "Video ",
                        i,
                        " metadata lists ",
                        frames_indices.size(),
                        " sampled frames, which gives ",
                        (frames_indices.size() + frames_per_timestamp - 1) / frames_per_timestamp,
                        " timestamps, but its grid_t is ",
                        grid_thw[0]);
        encoded.video_features =
            pixel_values_encoder().encode_pixel_values(qwen4_moe_utils::unpack_pixel_values(video));
        encoded.resized_source_size = ImageSize{grid_thw[1], grid_thw[2]};
        encoded.frame_num = grid_thw[0];
        encoded_videos.push_back(std::move(encoded));
    }
    return encoded_videos;
}

}  // namespace ov::genai
