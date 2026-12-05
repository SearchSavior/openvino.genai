# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Qwen4MoePipeline: Qwen4-MoE generation with images and videos preprocessed in Python.

The binding tests need no model. The model tests need an exported qwen4_moe folder in QWEN4_MOE_MODEL_PATH (a tiny
random one is enough) and compare Qwen4MoePipeline with VLMPipeline on the same folder: same compiled graphs, and the
same tokens whenever both get the same pixels. VLMPipeline runs with VISION_PREPROCESS=CPP there, its reference
preprocessing, which matches the Hugging Face processor.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
import openvino_genai as ov_genai
import pytest

MODEL_PATH = os.environ.get("QWEN4_MOE_MODEL_PATH")
pytestmark = pytest.mark.vlm
needs_model = pytest.mark.skipif(not MODEL_PATH, reason="QWEN4_MOE_MODEL_PATH is not set")

IMAGE_TAG = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_TAG = "<|vision_start|><|video_pad|><|vision_end|>"
PATCH_DIM = 3 * 2 * 16 * 16


def test_vision_config_defaults():
    config = ov_genai.Qwen4MoeVisionConfig()
    assert (config.patch_size, config.temporal_patch_size, config.merge_size) == (16, 2, 2)
    assert config.patch_dim == PATCH_DIM


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
def test_vision_input_copies_and_converts(dtype):
    pixels = np.arange(16 * PATCH_DIM, dtype=dtype).reshape(16, PATCH_DIM)
    vision_input = ov_genai.Qwen4MoeVisionInput(pixels, (1, 4, 4))
    pixels[:] = -1  # the input owns its copy
    assert vision_input.pixel_values.get_element_type() == ov.Type.f32
    assert list(vision_input.pixel_values.shape) == [16, PATCH_DIM]
    np.testing.assert_array_equal(
        vision_input.pixel_values.data, np.arange(16 * PATCH_DIM, dtype=dtype).reshape(16, PATCH_DIM).astype(np.float32)
    )
    assert list(vision_input.grid_thw) == [1, 4, 4]


def test_vision_input_from_ov_tensor_and_metadata():
    pixels = np.random.rand(2 * 4 * 4, PATCH_DIM).astype(np.float32)
    metadata = ov_genai.VideoMetadata()
    metadata.fps = 30.0
    metadata.frames_indices = [0, 15, 30, 45]
    vision_input = ov_genai.Qwen4MoeVisionInput(ov.Tensor(pixels), (2, 4, 4), metadata)
    np.testing.assert_array_equal(vision_input.pixel_values.data, pixels)
    assert vision_input.metadata.fps == 30.0
    assert list(vision_input.metadata.frames_indices) == [0, 15, 30, 45]


@pytest.fixture(scope="module")
def model_path():
    return Path(MODEL_PATH)


@pytest.fixture(scope="module")
def processor(model_path):
    pytest.importorskip("transformers")
    from openvino_genai.qwen4_moe import Qwen4MoeProcessor

    return Qwen4MoeProcessor(model_path)


@pytest.fixture(scope="module")
def pipe(model_path):
    return ov_genai.Qwen4MoePipeline(model_path, "CPU")


@pytest.fixture(scope="module")
def reference(model_path):
    previous = os.environ.get("VISION_PREPROCESS")
    os.environ["VISION_PREPROCESS"] = "CPP"
    try:
        yield ov_genai.VLMPipeline(model_path, "CPU")
    finally:
        if previous is None:
            os.environ.pop("VISION_PREPROCESS")
        else:
            os.environ["VISION_PREPROCESS"] = previous


def greedy(max_new_tokens=16):
    return ov_genai.GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False)


# Sizes that need no resize, so the Hugging Face processor and VLMPipeline's C++ preprocessing make the same pixels.
@pytest.fixture(scope="module")
def image():
    return (np.random.RandomState(0).rand(512, 736, 3) * 255).astype(np.uint8)


@pytest.fixture(scope="module")
def video():
    return (np.random.RandomState(1).rand(4, 256, 320, 3) * 255).astype(np.uint8)


@needs_model
def test_image_matches_vlm_pipeline(pipe, reference, processor, image):
    images = processor.preprocess_images([image])
    assert list(images[0].grid_thw) == [1, 32, 46]
    prompt = IMAGE_TAG + "Describe the image."
    result = pipe.generate(prompt, images=images, generation_config=greedy())
    expected = reference.generate(prompt, images=[ov.Tensor(image[None])], generation_config=greedy())
    assert result.texts == expected.texts
    assert result.perf_metrics.get_num_input_tokens() == expected.perf_metrics.get_num_input_tokens()


@needs_model
def test_video_matches_vlm_pipeline(pipe, reference, processor, video):
    videos = processor.preprocess_videos([video], fps=2.0, do_sample_frames=False)
    assert list(videos[0].grid_thw) == [2, 16, 20]
    metadata = ov_genai.VideoMetadata()
    metadata.fps = 2.0
    metadata.frames_indices = [0, 1, 2, 3]
    prompt = VIDEO_TAG + "What happens?"
    result = pipe.generate(prompt, videos=videos, generation_config=greedy())
    expected = reference.generate(
        prompt, videos=[ov.Tensor(video)], videos_metadata=[metadata], generation_config=greedy()
    )
    assert result.texts == expected.texts


@needs_model
def test_chat_history_matches_vlm_pipeline(pipe, reference, processor, image):
    def two_turns(pipeline, images):
        history = ov_genai.ChatHistory()
        history.append({"role": "user", "content": IMAGE_TAG + "What is it?"})
        first = pipeline.generate(history, images=images, videos=[], generation_config=greedy())
        history.append({"role": "assistant", "content": first.texts[0]})
        history.append({"role": "user", "content": "And the colour?"})
        second = pipeline.generate(history, images=[], videos=[], generation_config=greedy())
        return first.texts[0], second.texts[0]

    assert two_turns(pipe, processor.preprocess_images([image])) == two_turns(reference, [ov.Tensor(image[None])])


@needs_model
def test_streaming_and_kwargs(pipe, processor, image):
    images = processor.preprocess_images([image])
    chunks = []

    def streamer(text):
        chunks.append(text)
        return ov_genai.StreamingStatus.RUNNING

    result = pipe.generate(IMAGE_TAG + "Hi", images=images, streamer=streamer, max_new_tokens=8, do_sample=False)
    assert "".join(chunks) == result.texts[0]
    assert result.perf_metrics.get_num_generated_tokens() <= 8


@needs_model
@pytest.mark.parametrize(
    "shape, grid, message",
    [
        ((10, PATCH_DIM), (1, 4, 4), "needs 16"),
        ((16, 100), (1, 4, 4), "must have shape"),
        ((1, 16, PATCH_DIM), (1, 4, 4), "must have shape"),
        ((9, PATCH_DIM), (1, 3, 3), "divisible by merge_size"),
        ((32, PATCH_DIM), (2, 4, 4), "grid_t"),
    ],
)
def test_rejects_malformed_inputs(pipe, shape, grid, message):
    bad = ov_genai.Qwen4MoeVisionInput(np.zeros(shape, np.float32), grid)
    with pytest.raises(RuntimeError, match=message):
        pipe.generate(IMAGE_TAG + "x", images=[bad], generation_config=greedy(1))


@needs_model
def test_rejects_other_model_types(tmp_path, model_path):
    for item in model_path.iterdir():
        (tmp_path / item.name).symlink_to(item)
    config = (model_path / "config.json").read_text().replace('"qwen4_moe"', '"qwen3_vl"')
    (tmp_path / "config.json").unlink()
    (tmp_path / "config.json").write_text(config)
    with pytest.raises(RuntimeError, match="qwen4_moe"):
        ov_genai.Qwen4MoePipeline(tmp_path, "CPU")


@needs_model
@pytest.mark.parametrize("backend", ["PA", "SDPA"])
def test_same_compiled_graphs_as_vlm_pipeline(tmp_path, model_path, backend, monkeypatch):
    """CACHE_DIR names each blob by a hash of the transformed graph and the compile properties. Every model but the
    vision embeddings one (compiled without the fused preprocessing) must hash the same as in VLMPipeline."""
    monkeypatch.delenv("VISION_PREPROCESS", raising=False)
    blobs = {}
    for name, cls in (("vlm", ov_genai.VLMPipeline), ("qwen4_moe", ov_genai.Qwen4MoePipeline)):
        cache_dir = tmp_path / name
        pipeline = cls(model_path, "CPU", ATTENTION_BACKEND=backend, CACHE_DIR=str(cache_dir))
        del pipeline
        blobs[name] = {blob.name for blob in cache_dir.glob("*.blob")}
    assert len(blobs["vlm"]) == len(blobs["qwen4_moe"])
    assert len(blobs["vlm"] & blobs["qwen4_moe"]) == len(blobs["vlm"]) - 1
    shutil.rmtree(tmp_path, ignore_errors=True)
