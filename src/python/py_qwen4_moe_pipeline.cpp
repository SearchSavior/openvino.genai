// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cstring>
#include <filesystem>
#include <optional>

#include "openvino/genai/visual_language/qwen4_moe_pipeline.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

namespace {

constexpr char vision_input_docstring[] = R"(
    One image or video preprocessed outside OpenVINO GenAI, for Qwen4MoePipeline.

    pixel_values: float32 [grid_t * grid_h * grid_w, 3 * temporal_patch_size * patch_size ** 2], an openvino.Tensor
        or any array numpy accepts: the `pixel_values` (image) or `pixel_values_videos` (video) rows of this one input,
        as the Hugging Face Qwen2-VL image processor or Qwen3-VL video processor returns them.
    grid_thw: (grid_t, grid_h, grid_w), the matching `image_grid_thw` or `video_grid_thw` row. grid_t is 1 for an image.
    metadata: videos only. fps of the source and source indices of the sampled frames, used for the frame timestamps
        of the prompt. Empty frames_indices number the frames 0..N-1, and fps 0 is read as 24.
)";

constexpr char pipeline_docstring[] = R"(
    Qwen4-MoE (model_type qwen4_moe) generation pipeline that takes images and videos preprocessed in Python.

    The language model, vision merger, position and n-gram models are built exactly as VLMPipeline builds them for the
    same folder, device and properties (attention backend, graph transformations, compile properties). The vision
    embeddings model is compiled without the image preprocessing VLMPipeline fuses into it, because its input is
    already preprocessed.
)";

constexpr char generate_docstring[] = R"(
    Generates a response with preprocessed images and videos.

    :param prompt: The prompt, or a ChatHistory. Mark each image with <|vision_start|><|image_pad|><|vision_end|> and
        each video with <|vision_start|><|video_pad|><|vision_end|>; tags pair with inputs in order. Untagged inputs
        are prepended.
    :param images: Preprocessed images.
    :param videos: Preprocessed videos.
    :param generation_config: Generation config. Defaults to the pipeline's.
    :param streamer: A streamer callback or StreamerBase.
    :param kwargs: GenerationConfig fields to override.
    :return: VLMDecodedResults
)";

// Copies into a tensor the pipeline owns: a tensor that shares a numpy buffer does not keep the buffer alive.
ov::Tensor to_f32_tensor(const py::object& array) {
    if (py::isinstance<ov::Tensor>(array)) {
        const auto tensor = array.cast<ov::Tensor>();
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f32,
                        "pixel_values must be float32, got ",
                        tensor.get_element_type());
        ov::Tensor owned(ov::element::f32, tensor.get_shape());
        tensor.copy_to(owned);
        return owned;
    }
    const auto contiguous = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(array);
    OPENVINO_ASSERT(contiguous, "pixel_values must be an openvino.Tensor or an array convertible to float32");
    ov::Shape shape(contiguous.shape(), contiguous.shape() + contiguous.ndim());
    ov::Tensor owned(ov::element::f32, shape);
    std::memcpy(owned.data(), contiguous.data(), owned.get_byte_size());
    return owned;
}

ov::genai::GenerationConfig resolve_config(const ov::genai::Qwen4MoePipeline& pipe,
                                           const std::optional<ov::genai::GenerationConfig>& generation_config,
                                           const py::kwargs& kwargs) {
    return pyutils::update_config_from_kwargs(generation_config.value_or(pipe.get_generation_config()), kwargs);
}

template <typename Input>
py::object generate(ov::genai::Qwen4MoePipeline& pipe,
                    const Input& input,
                    const std::vector<ov::genai::Qwen4MoeVisionInput>& images,
                    const std::vector<ov::genai::Qwen4MoeVisionInput>& videos,
                    const std::optional<ov::genai::GenerationConfig>& generation_config,
                    const pyutils::PyBindStreamerVariant& py_streamer,
                    const py::kwargs& kwargs) {
    const auto config = resolve_config(pipe, generation_config, kwargs);
    const ov::genai::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
    ov::genai::VLMDecodedResults results;
    {
        py::gil_scoped_release release;
        results = pipe.generate(input, images, videos, config, streamer);
    }
    return py::cast(results);
}

}  // namespace

void init_qwen4_moe_pipeline(py::module_& m) {
    py::class_<ov::genai::Qwen4MoeVisionInput>(m, "Qwen4MoeVisionInput", vision_input_docstring)
        .def(py::init([](const py::object& pixel_values,
                         const std::array<size_t, 3>& grid_thw,
                         const std::optional<ov::genai::VideoMetadata>& metadata) {
                 ov::genai::Qwen4MoeVisionInput input;
                 input.pixel_values = to_f32_tensor(pixel_values);
                 input.grid_thw = grid_thw;
                 input.metadata = metadata.value_or(ov::genai::VideoMetadata{});
                 return input;
             }),
             py::arg("pixel_values"),
             py::arg("grid_thw"),
             py::arg("metadata") = std::nullopt)
        .def_readwrite("pixel_values", &ov::genai::Qwen4MoeVisionInput::pixel_values)
        .def_readwrite("grid_thw", &ov::genai::Qwen4MoeVisionInput::grid_thw)
        .def_readwrite("metadata", &ov::genai::Qwen4MoeVisionInput::metadata);

    py::class_<ov::genai::Qwen4MoeVisionConfig>(m,
                                                "Qwen4MoeVisionConfig",
                                                "Static shape parameters of the Qwen4-MoE vision tower.")
        .def(py::init<>())
        .def_readwrite("patch_size", &ov::genai::Qwen4MoeVisionConfig::patch_size)
        .def_readwrite("temporal_patch_size", &ov::genai::Qwen4MoeVisionConfig::temporal_patch_size)
        .def_readwrite("merge_size", &ov::genai::Qwen4MoeVisionConfig::merge_size)
        .def_property_readonly("patch_dim", &ov::genai::Qwen4MoeVisionConfig::patch_dim);

    py::class_<ov::genai::Qwen4MoePipeline>(m, "Qwen4MoePipeline", pipeline_docstring)
        .def(
            py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release release;
                return std::make_unique<ov::genai::Qwen4MoePipeline>(models_path, device, properties);
            }),
            py::arg("models_path"),
            py::arg("device") = "CPU",
            R"(
                Qwen4MoePipeline constructor.
                models_path (os.PathLike): Folder with the exported Qwen4-MoE model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Pipeline and device properties, as VLMPipeline takes them.
             )")
        .def(
            "generate",
            [](ov::genai::Qwen4MoePipeline& pipe,
               const std::string& prompt,
               const std::vector<ov::genai::Qwen4MoeVisionInput>& images,
               const std::vector<ov::genai::Qwen4MoeVisionInput>& videos,
               const std::optional<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& streamer,
               const py::kwargs& kwargs) -> py::typing::Union<ov::genai::VLMDecodedResults> {
                return generate(pipe, prompt, images, videos, generation_config, streamer, kwargs);
            },
            py::arg("prompt"),
            py::arg("images") = std::vector<ov::genai::Qwen4MoeVisionInput>{},
            py::arg("videos") = std::vector<ov::genai::Qwen4MoeVisionInput>{},
            py::arg("generation_config") = std::nullopt,
            py::arg("streamer") = std::monostate(),
            generate_docstring)
        .def(
            "generate",
            [](ov::genai::Qwen4MoePipeline& pipe,
               const ov::genai::ChatHistory& history,
               const std::vector<ov::genai::Qwen4MoeVisionInput>& images,
               const std::vector<ov::genai::Qwen4MoeVisionInput>& videos,
               const std::optional<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& streamer,
               const py::kwargs& kwargs) -> py::typing::Union<ov::genai::VLMDecodedResults> {
                return generate(pipe, history, images, videos, generation_config, streamer, kwargs);
            },
            py::arg("history"),
            py::arg("images") = std::vector<ov::genai::Qwen4MoeVisionInput>{},
            py::arg("videos") = std::vector<ov::genai::Qwen4MoeVisionInput>{},
            py::arg("generation_config") = std::nullopt,
            py::arg("streamer") = std::monostate(),
            generate_docstring)
        .def("get_tokenizer", &ov::genai::Qwen4MoePipeline::get_tokenizer)
        .def("get_generation_config",
             &ov::genai::Qwen4MoePipeline::get_generation_config,
             py::return_value_policy::copy)
        .def("set_generation_config", &ov::genai::Qwen4MoePipeline::set_generation_config, py::arg("config"))
        .def("get_vision_config", &ov::genai::Qwen4MoePipeline::get_vision_config);
}
