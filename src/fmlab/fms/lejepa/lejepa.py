import sys

from huggingface_hub import snapshot_download
from transformers import AutoModel

from fmlab.fms.vision import VisionEncoder


class LeJEPA(VisionEncoder):
    def __init__(self, model_id, batch_size=8, transforms=None):
        model_path = snapshot_download(repo_id=model_id)
        if model_path not in sys.path:
            sys.path.insert(0, model_path)
        super().__init__(model_id=model_path, model_class=AutoModel,
                         output_key="latent", batch_size=batch_size,
                         transforms=transforms, model_kwargs={"trust_remote_code": True})

    def _forward(self, inputs):
        return self.model(inputs["pixel_values"]) # preserve the custom checkpoint's positional image-only API.
