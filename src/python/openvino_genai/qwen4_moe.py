# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Python-side image and video preprocessing for Qwen4MoePipeline.

Qwen4MoePipeline takes images and videos already resized, normalized and cut into patches. This module produces
those inputs with the Hugging Face processors the model was trained with (Qwen2-VL image processor, Qwen3-VL video
processor), configured from the exported model folder, so the result matches the reference implementation.

Example::

    import openvino_genai as ov_genai
    from openvino_genai.qwen4_moe import Qwen4MoeProcessor

    pipe = ov_genai.Qwen4MoePipeline(model_dir, "GPU")
    processor = Qwen4MoeProcessor(model_dir)
    images = processor.preprocess_images([Image.open("cat.png")])
    prompt = "<|vision_start|><|image_pad|><|vision_end|>What is in the image?"
    print(pipe.generate(prompt, images=images, max_new_tokens=64))

Needs ``transformers`` (and ``torch``/``torchvision`` for the fast processors).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from .py_openvino_genai import Qwen4MoeVisionInput, VideoMetadata

logger = logging.getLogger(__name__)

IMAGE_TAG = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_TAG = "<|vision_start|><|video_pad|><|vision_end|>"

_PREPROCESSOR_CONFIG = "preprocessor_config.json"
_VIDEO_PREPROCESSOR_CONFIG = "video_preprocessor_config.json"


def _to_numpy_image(image: Any) -> Any:
    """PIL images pass through. Arrays (and openvino.Tensor) become HWC uint8 numpy arrays."""
    if hasattr(image, "convert") and hasattr(image, "size"):
        return image.convert("RGB")
    array = np.asarray(getattr(image, "data", image))
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected an HWC image, got shape {array.shape}")
    return array


def _to_numpy_video(video: Any) -> np.ndarray:
    """A [T, H, W, C] uint8 array, a list of frames, or an openvino.Tensor become a THWC numpy array."""
    if isinstance(video, (list, tuple)):
        return np.stack([np.asarray(_to_numpy_image(frame)) for frame in video])
    array = np.asarray(getattr(video, "data", video))
    if array.ndim != 4:
        raise ValueError(f"Expected a [frames, height, width, channels] video, got shape {array.shape}")
    return array


def _split_by_grid(pixel_values: np.ndarray, grid_thw: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    """Cut the processor's batched rows back into one block per input."""
    pixel_values = np.ascontiguousarray(pixel_values, dtype=np.float32)
    grids = [tuple(int(v) for v in row) for row in np.asarray(grid_thw).reshape(-1, 3)]
    offsets = np.cumsum([0] + [t * h * w for t, h, w in grids])
    if offsets[-1] != pixel_values.shape[0]:
        raise ValueError(f"pixel_values has {pixel_values.shape[0]} rows but grid_thw adds up to {offsets[-1]}")
    return [(pixel_values[offsets[i] : offsets[i + 1]], grids[i]) for i in range(len(grids))]


def _to_numpy(value: Any) -> np.ndarray:
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class Qwen4MoeProcessor:
    """Preprocesses images and videos for Qwen4MoePipeline with the model's own Hugging Face processors.

    :param models_path: The exported model folder (preprocessor_config.json, and video_preprocessor_config.json when
        the export has it).
    :param image_processor: An image processor to use instead of the one configured from the folder.
    :param video_processor: A video processor to use instead of the one configured from the folder. Without
        video_preprocessor_config.json the Qwen3-VL video processor is built from the image settings and its defaults.
    """

    def __init__(self, models_path: str | PathLike, image_processor: Any = None, video_processor: Any = None):
        self.models_path = Path(models_path)
        self._image_processor = image_processor
        self._video_processor = video_processor

    @property
    def image_processor(self) -> Any:
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            self._image_processor = AutoImageProcessor.from_pretrained(self.models_path)
        return self._image_processor

    @property
    def video_processor(self) -> Any:
        if self._video_processor is None:
            if (self.models_path / _VIDEO_PREPROCESSOR_CONFIG).exists():
                from transformers import AutoVideoProcessor

                self._video_processor = AutoVideoProcessor.from_pretrained(self.models_path)
            else:
                from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

                image_config = json.loads((self.models_path / _PREPROCESSOR_CONFIG).read_text())
                shared = {
                    key: image_config[key]
                    for key in ("patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std")
                    if key in image_config
                }
                logger.warning(
                    "%s has no %s; using the Qwen3-VL video processor defaults with %s",
                    self.models_path,
                    _VIDEO_PREPROCESSOR_CONFIG,
                    shared,
                )
                self._video_processor = Qwen3VLVideoProcessor(**shared)
        return self._video_processor

    def preprocess_images(self, images: Iterable[Any], **processor_kwargs: Any) -> list[Qwen4MoeVisionInput]:
        """Resize, normalize and patch images.

        :param images: PIL images, HWC uint8 arrays or openvino.Tensor.
        :param processor_kwargs: Overrides for the image processor call, for example ``size``.
        :return: One Qwen4MoeVisionInput per image, in order.
        """
        images = [_to_numpy_image(image) for image in images]
        if not images:
            return []
        outputs = self.image_processor(images=images, return_tensors="np", **processor_kwargs)
        return [
            Qwen4MoeVisionInput(pixel_values, grid_thw)
            for pixel_values, grid_thw in _split_by_grid(
                _to_numpy(outputs["pixel_values"]), _to_numpy(outputs["image_grid_thw"])
            )
        ]

    def preprocess_videos(
        self,
        videos: Iterable[Any],
        fps: float | Sequence[float | None] | None = None,
        **processor_kwargs: Any,
    ) -> list[Qwen4MoeVisionInput]:
        """Sample frames, then resize, normalize and patch videos.

        :param videos: [frames, height, width, 3] uint8 arrays, lists of frames, or openvino.Tensor.
        :param fps: Frame rate of each source video, one value for all, or None when unknown (read as 24 by the
            sampling and the timestamps, as in the reference processor).
        :param processor_kwargs: Overrides for the video processor call, for example ``fps`` (target sampling rate),
            ``num_frames`` or ``do_sample_frames``.
        :return: One Qwen4MoeVisionInput per video, in order, with the sampled frame indices and source fps as metadata.
        """
        videos = [_to_numpy_video(video) for video in videos]
        if not videos:
            return []
        if fps is None or isinstance(fps, (int, float)):
            fps = [fps] * len(videos)
        if len(fps) != len(videos):
            raise ValueError(f"Got {len(fps)} fps values for {len(videos)} videos")
        metadata = [
            {"total_num_frames": int(video.shape[0]), "fps": None if rate is None else float(rate)}
            for video, rate in zip(videos, fps)
        ]
        outputs = self.video_processor(
            videos=videos, video_metadata=metadata, return_metadata=True, return_tensors="np", **processor_kwargs
        )
        sampled = outputs.get("video_metadata") or [None] * len(videos)
        inputs = []
        for (pixel_values, grid_thw), meta in zip(
            _split_by_grid(_to_numpy(outputs["pixel_values_videos"]), _to_numpy(outputs["video_grid_thw"])), sampled
        ):
            inputs.append(Qwen4MoeVisionInput(pixel_values, grid_thw, _to_video_metadata(meta)))
        return inputs


def _to_video_metadata(meta: Mapping[str, Any] | Any | None) -> VideoMetadata:
    result = VideoMetadata()
    if meta is None:
        return result
    fps = meta["fps"] if isinstance(meta, Mapping) else getattr(meta, "fps", None)
    indices = meta["frames_indices"] if isinstance(meta, Mapping) else getattr(meta, "frames_indices", None)
    if fps is not None:
        result.fps = float(fps)
    if indices is not None:
        result.frames_indices = [int(i) for i in np.asarray(indices).reshape(-1)]
    return result


__all__ = ["IMAGE_TAG", "VIDEO_TAG", "Qwen4MoeProcessor"]
