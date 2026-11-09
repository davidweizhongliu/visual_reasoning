"""Relative depth for one image with Depth Anything V2 Small (Apache-2.0), run in a torch environment.

  depth_worker.py <model_dir> <image.png> <out.npy>

Writes the model's relative inverse depth (disparity: larger = nearer) at the image's own resolution, float32.
Affine-invariant: values order points by distance within this image; they are not metres."""
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main():
    model_dir, image_path, out_path = sys.argv[1:4]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    image = Image.open(image_path).convert('RGB')
    inputs = processor(images=image, return_tensors='pt').to(device)
    with torch.no_grad():
        predicted = model(**inputs).predicted_depth
    disparity = torch.nn.functional.interpolate(predicted.unsqueeze(1), size=image.size[::-1], mode='bicubic',
                                                align_corners=False).squeeze().float().cpu().numpy()
    np.save(out_path, disparity.astype(np.float32))


if __name__ == '__main__':
    main()
