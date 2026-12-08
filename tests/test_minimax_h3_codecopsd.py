import tempfile
import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, MiniMaxH3Unit_PackedSequenceBuilder
from diffsynth.utils.data.minimax_h3_codecopsd import reference_token_masks


class MiniMaxH3CodecOPSDTests(unittest.TestCase):
    def test_codec_keeps_match_reference_reader(self):
        try:
            import codecopsd_codec
            import imageio_ffmpeg
            reader_version = version("codecopsd-codec")
        except (ImportError, PackageNotFoundError):
            self.skipTest("CodecOPSD reader and imageio-ffmpeg are optional.")
        if reader_version != "0.1.0" or not imageio_ffmpeg.get_ffmpeg_version().startswith("7.0.2"):
            self.skipTest("These mask fixtures use codecopsd-codec 0.1.0 and FFmpeg 7.0.2.")

        # Integer pixel coordinates keep the fixture independent of drawing libraries.
        y, x = np.indices((96, 160))
        frames = []
        for i in range(22):
            pixels = np.uint8(40 + x * 51 // 160 + y * 7 // 96)
            col = 10 + 2 * i
            pixels[12:79, col:col + 5] = 211
            pixels[19:24, col:col + 35] = 147
            stripe = np.s_[55:80, 88:124]
            pixels[stripe] = 80 + 80 * (((x[stripe] + i) // 3 + y[stripe] // 5) % 2)
            frames.append(Image.fromarray(pixels).convert("RGB"))

        # Golden row indices were computed with codecopsd.codec_pruning.prune on these pixels.
        video_rows = [0, 1, 2, 3, 4, 7, 8, 10, 12, 13, 20, 23, 27, 28, 30, 38, 42, 43,
                      51, 57, 58, 66, 68, 72, 73, 87, 88, 91, 96, 97, 102, 103]
        for count, starts, dit_rows, vlm_rows in (
            (1, [0], [0, 7, 8, 12, 13], [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13]),
            (22, [0, 1, 5, 9, 13, 17, 18], video_rows, video_rows),
        ):
            with self.subTest(frames=count):
                dit, vlm = reference_token_masks(frames[:count], starts)
                for mask, expected in ((dit, dit_rows), (vlm, vlm_rows)):
                    self.assertEqual(mask.shape, (len(starts), 3, 5))
                    self.assertEqual(mask.dtype, torch.bool)
                    self.assertEqual(mask.flatten().nonzero().flatten().tolist(), expected)

    def test_mixed_reference_packing_preserves_dense_coordinates(self):
        pipe = MiniMaxH3Pipeline(device="cpu")
        unit = MiniMaxH3Unit_PackedSequenceBuilder()
        picture = {"kind": "image", "latent_t": 1, "latent_h": 2, "latent_w": 4}
        blocks = [picture, {"kind": "audio", "ref_audio_t": 1}, {**picture, "kind": "video_audio", "ref_audio_t": 1}]
        inputs = dict(video_latents=torch.zeros(1, 24, 1, 2, 4), audio_latents=torch.zeros(2, 32, 1), ref_blocks=blocks)
        tags = torch.tensor([1, 0, 1, 0])
        prompt = torch.zeros(4, 8)
        dense = unit.process(pipe, prompt, text_token_tags=tags, **inputs)["packed"]
        text_keep = torch.tensor([True, False, True, True])
        compact = unit.process(
            pipe, prompt[text_keep], text_token_tags=tags[text_keep], codecopsd_text_keep=text_keep,
            codecopsd_ref_keep=torch.tensor([False, True, True, False]), **inputs,
        )["packed"]
        rows = [0, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15]
        self.assertEqual(compact["cu_seqlens"].tolist(), [0, len(rows), 64])
        self.assertEqual(compact["text_pos"].tolist(), [0, 1, 2])
        self.assertEqual(compact["img_pos"].tolist(), [3, 8, 11, 12])
        self.assertEqual(compact["audio_pos"].tolist(), [4, 5, 6, 7, 9, 10])
        torch.testing.assert_close(compact["img_position_ids"][:, :len(rows)], dense["img_position_ids"][:, rows])
        torch.testing.assert_close(compact["token_tags"][:len(rows)], dense["token_tags"][rows])
        self.assertTrue((compact["token_tags"][len(rows):] == -1).all())

    @torch.no_grad()
    def test_loaded_lora_updates_only_reference_keys_and_values(self):
        pipe = MiniMaxH3Pipeline(device="cpu", torch_dtype=torch.float32)
        pipe.dit = MiniMaxH3DiT(
            num_layers=1, token_refiner_num_layers=0, hidden_size=4, num_attention_heads=2, attention_head_dim=2,
            ffn_hidden_size=8, text_dim=4, timestep_input_dim=4, time_embed_hidden_size=4, time_embed_dim=2,
            adaln_out_features=72, final_adaln_out_features=8,
        )
        projection = pipe.dit.blocks[0].attn.qkv_proj
        projection.weight.zero_()
        up = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        weights = {}
        for name, sign in (("k", 1), ("v", -1)):
            prefix = f"transformer_blocks.0.attn.to_{name}"
            weights[prefix + ".lora_A.weight"] = torch.eye(2, 4)
            weights[prefix + ".lora_B.weight"] = sign * up
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "adapter.safetensors")
            save_file(weights, path, metadata={"gazer": "codec", "lora_alpha": "4.0", "vlm_drop": "true"})
            pipe.load_lora(pipe.dit, path, alpha=0.25, verbose=0)
        adapter = pipe.codecopsd_lora
        x = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        rows = torch.tensor([1, 4])
        expected = torch.zeros(5, 12)
        keys = (x[rows, :2] @ up.T) * 0.5  # file alpha 4 * multiplier 0.25 / rank 2
        expected[rows, 2:4], expected[rows, 4:6] = keys[:, :2], -keys[:, :2]
        expected[rows, 8:10], expected[rows, 10:12] = keys[:, 2:], -keys[:, 2:]
        with adapter.reference_rows(rows):
            torch.testing.assert_close(projection(x), expected)
        self.assertEqual(projection(x).count_nonzero().item(), 0)
        pipe.clear_lora(verbose=0)
        with adapter.reference_rows(rows):
            self.assertEqual(projection(x).count_nonzero().item(), 0)
