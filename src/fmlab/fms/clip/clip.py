from transformers import CLIPVisionModelWithProjection

from fmlab.fms.vision import VisionEncoder


class CLIP(VisionEncoder):
    def __init__(self, model_id="openai/clip-vit-base-patch32", batch_size=64, transforms=None):
        super().__init__(model_id=model_id, model_class=CLIPVisionModelWithProjection,
                         output_key="image_embeds", batch_size=batch_size,
                         transforms=transforms)
