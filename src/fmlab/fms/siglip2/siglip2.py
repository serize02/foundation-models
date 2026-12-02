from transformers import SiglipVisionModel

from fmlab.fms.vision import VisionEncoder


class SigLIP2(VisionEncoder):
    def __init__(self, model_id="google/siglip2-base-patch16-224", batch_size=64, transforms=None):
        super().__init__(model_id=model_id, model_class=SiglipVisionModel,
                         output_key="pooler_output", batch_size=batch_size,
                         transforms=transforms)
