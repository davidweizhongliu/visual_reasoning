"""Shared image/video loading for the model smoke tests."""

import requests
from PIL import Image

DEFAULT_IMAGE = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png"


def load_image(path_or_url):
    """Load an image from a local path or an http(s) URL."""
    if path_or_url.startswith(("http://", "https://")):
        return Image.open(requests.get(path_or_url, stream=True).raw).convert("RGB")
    return Image.open(path_or_url).convert("RGB")


def load_video(video_file, num_frames=32):
    """Sample num_frames evenly from a video, returning (frames, timestamps_sec).

    Frames are taken at the midpoint of each of num_frames equal segments, so
    the first and last sample sit half a segment in from the ends.
    """
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("torch")
    vr = VideoReader(video_file)
    duration = len(vr)
    fps = vr.get_avg_fps()

    frame_indices = [int(duration / num_frames * (i + 0.5)) for i in range(num_frames)]
    timestamps = [idx / fps for idx in frame_indices]
    frames = vr.get_batch(frame_indices).numpy()
    return [Image.fromarray(fr).convert("RGB") for fr in frames], timestamps
