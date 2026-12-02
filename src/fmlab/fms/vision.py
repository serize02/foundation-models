import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoImageProcessor

from fmlab.datatools.tsdataset import TSDataset


class VisionEncoder:
    def __init__(self, model_id, model_class, output_key, batch_size=64, transforms=None,
                 model_kwargs=None):
        self.batch_size = batch_size
        self.transforms = transforms
        self.output_key = output_key
        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "mps" if torch.backends.mps.is_available()
                                   else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = model_class.from_pretrained(model_id, **(model_kwargs or {}))
        self.model.to(self.device).eval()

    def _forward(self, inputs):
        return self.model(**inputs, return_dict=True)

    def embed(self, X):
        loader = DataLoader(TSDataset(X, self.transforms),
                            batch_size=self.batch_size, shuffle=False)
        embeddings = []
        with torch.inference_mode():
            for batch in tqdm(loader, unit="batch"):
                images = [image.numpy().astype(np.uint8) for image in batch]
                inputs = self.processor(images=images, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                outputs = self._forward(inputs)
                embeddings.append(outputs[self.output_key].cpu().numpy())
        return np.concatenate(embeddings)
