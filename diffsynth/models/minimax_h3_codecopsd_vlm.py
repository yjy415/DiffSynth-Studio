from bisect import bisect_right
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from .minimax_h3_text_encoder import sample_qwen_video_frames


# Separate simultaneous encodes that share a Qwen language model. Each call owns its hook.
_active_encode = ContextVar("minimax_h3_codecopsd_encode", default=None)


def vision_token_keep(ref_blocks, masks, processor, image_grid, video_grid):
    """Map each reference mask to its Qwen vision placeholders, in presentation order."""
    images = iter(image_grid if image_grid is not None else ())
    videos = iter(video_grid if video_grid is not None else ())
    merge = processor.image_processor.merge_size
    visual_blocks = (block for block in ref_blocks if block["kind"] != "audio")
    pieces = []
    for block, (mask, starts) in zip(visual_blocks, masks, strict=True):
        if block["kind"] == "image":
            _, h, w = map(int, next(images))
            slices = mask
        else:
            n, h, w = map(int, next(videos))
            picked, _ = sample_qwen_video_frames(range(len(block["prepared_frames"])))
            group = processor.video_processor.temporal_patch_size
            if n != (len(picked) + group - 1) // group:
                raise ValueError("CodecOPSD video sampling does not match the processor's temporal grid.")
            slices = []
            first = 0
            for i in range(n):
                last = picked[min((i + 1) * group, len(picked)) - 1]
                lo = bisect_right(starts, first) - 1
                hi = bisect_right(starts, last)
                slices.append(mask[lo:hi].any(dim=0))
                first = last + 1
            slices = torch.stack(slices)
        # A merged vision patch is kept if any overlapping H3 patch survived.
        pooled = F.adaptive_max_pool2d(slices[:, None].float(), (h // merge, w // merge))
        pieces.append(pooled.flatten().bool())
    return torch.cat(pieces)


def encode_with_vision_mask(encoder, kwargs, keep):
    """Run the full vision tower and remove dropped rows at the language model boundary."""
    rows = None

    def select_rows(module, args, inputs):
        nonlocal rows
        if _active_encode.get() is not select_rows:
            return
        visual = inputs["visual_pos_masks"]
        if visual.shape[0] != 1 or int(visual.sum()) != keep.numel():
            raise ValueError("CodecOPSD reference masks and Qwen visual placeholders do not align.")
        vision_keep = keep.to(visual.device)
        rows = torch.ones_like(visual[0])
        rows[visual[0]] = vision_keep
        inputs = dict(inputs)
        for name in ("inputs_embeds", "attention_mask", "visual_pos_masks"):
            inputs[name] = inputs[name][:, rows]
        inputs["position_ids"] = inputs["position_ids"][..., rows]
        inputs["deepstack_visual_embeds"] = [value[vision_keep] for value in inputs["deepstack_visual_embeds"]]
        return args, inputs

    handle = encoder.model.language_model.register_forward_pre_hook(select_rows, with_kwargs=True)
    token = _active_encode.set(select_rows)
    try:
        hidden = encoder(**kwargs)
    finally:
        _active_encode.reset(token)
        handle.remove()
    if rows is None or hidden.shape[0] != int(rows.sum()):
        raise ValueError("CodecOPSD expected one text embedding per retained presentation row.")
    return hidden, rows.cpu()
