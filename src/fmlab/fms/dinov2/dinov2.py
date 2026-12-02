from transformers import Dinov2Model

from fmlab.fms.vision import VisionEncoder


class DINOv2(VisionEncoder):
    def __init__(self, model_id="facebook/dinov2-base", batch_size=64, transforms=None):
        super().__init__(model_id=model_id, model_class=Dinov2Model,
                         output_key="pooler_output", batch_size=batch_size,
                         transforms=transforms)
