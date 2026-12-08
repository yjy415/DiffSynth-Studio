"""Reference-token selection for CodecOPSD (Wang et al., arXiv:2611.31184)."""

import os
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch


def _codec_signals(frames, token_starts):
    try:
        from codecopsd_codec import read
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as error:
        raise ImportError(
            "CodecOPSD reference pruning requires imageio-ffmpeg==0.7.0 and the codecopsd-codec "
            "reader for your platform from https://github.com/Kiteretsu77/CodecOPSD/releases/tag/v0.1.0."
        ) from error

    width, height = frames[0].size
    pad_h, pad_w = -height % 32, -width % 32
    h, w = height + pad_h, width + pad_w
    preset, crf, gop = ("superfast", "35", 1) if len(frames) == 1 else ("ultrafast", "33", 250)
    with TemporaryDirectory() as directory:
        path = os.path.join(directory, "reference.mp4")
        command = [
            get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{w}x{h}", "-framerate", "16", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", preset, "-crf", crf, "-pix_fmt", "yuv444p", "-threads", str(max(1, h // 32)),
            "-g", str(gop), "-x264-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:aq-mode=0", path,
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for frame in frames:
                    if frame.size != (width, height):
                        raise ValueError("All frames of a CodecOPSD reference must have the same size.")
                    rgb = np.asarray(frame if frame.mode == "RGB" else frame.convert("RGB"))
                    if pad_h or pad_w:
                        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                    stream.write(rgb)
            if encoder.wait():
                raise subprocess.CalledProcessError(encoder.returncode, command)
        motion_bytes, residual_bytes, skip_bytes = read(path, len(frames), h, w, min(8, os.cpu_count() or 1))

    # Each visual token covers four 16x16 macroblocks. The reader reports squared
    # vector length and summed absolute residual. A skipped macroblock contributes zero.
    shape = (len(frames), h // 32, 2, w // 32, 2)
    coded = np.frombuffer(skip_bytes, np.uint8).reshape(shape) == 0
    motion = (np.frombuffer(motion_bytes, np.int32).reshape(shape) * coded).max(axis=(2, 4))
    residual = (np.frombuffer(residual_bytes, np.int32).reshape(shape) * coded).sum(axis=(2, 4))
    motion = np.maximum.reduceat(motion, token_starts, axis=0).astype(np.float32)
    residual = np.maximum.reduceat(residual, token_starts, axis=0).astype(np.float32)
    return np.sqrt(motion), residual / 1024


def _percentile_rank(values):
    flat = values.ravel()
    sorted_values = np.sort(flat)
    if sorted_values[0] == sorted_values[-1]:
        return np.zeros_like(flat)
    left = np.searchsorted(sorted_values, flat, side="left")
    right = np.searchsorted(sorted_values, flat, side="right")
    return (left + right - 1).astype(np.float32) * 0.5 / (flat.size - 1)


def reference_token_masks(frames, token_starts):
    """Return CPU boolean DiT and VLM keep masks for one prepared H3 visual reference.

    `frames` contains PIL frames in presentation order. `token_starts` contains the
    first pixel-frame index of each VAE token frame, including zero.
    """
    if not len(frames):
        raise ValueError("CodecOPSD requires at least one reference frame.")
    starts = np.asarray(token_starts)
    if (starts.ndim != 1 or not starts.size or not np.issubdtype(starts.dtype, np.integer)
            or starts[0] != 0 or np.any(starts[1:] <= starts[:-1]) or starts[-1] >= len(frames)):
        raise ValueError("CodecOPSD token_starts must be increasing frame indices beginning at zero.")
    motion, residual = _codec_signals(frames, starts)
    h, w = residual.shape[1] * 32, residual.shape[2] * 32
    picture = len(frames) == 1
    motion_cutoff = np.float32((4.0 if picture else 5.0) * (h * w / (480 * 640)) ** 0.5)
    residual_cutoff = np.float32(1.5 * (1024 / max(1024, min(h, w))) ** 0.5 if picture else 1.0)
    keep = (motion >= motion_cutoff) | (residual > residual_cutoff)
    drop = 0.70
    if not picture and 1 - keep.mean() < drop:
        count = max(1, round((1 - drop) * keep.size))
        priority = _percentile_rank(residual) * (1 + _percentile_rank(motion))
        keep.fill(False)
        keep.flat[np.argsort(-priority, kind="stable")[:count]] = True
    if not keep.any():
        keep.flat[0] = True
    vlm_keep = keep.copy()
    if picture:
        vlm_keep |= (motion >= motion_cutoff * 0.25) | (residual > residual_cutoff * 0.25)
    return torch.from_numpy(keep), torch.from_numpy(vlm_keep)
