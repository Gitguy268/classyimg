import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

BACKBONE = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
DOCLING = "ibm-granite/granite-docling-v2-2b"
DOCLING_REV = "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class ClassyImg:
    def __init__(self, checkpoint=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.processor = AutoProcessor.from_pretrained(BACKBONE, revision=REVISION)
        self.encoder = AutoModel.from_pretrained(BACKBONE, revision=REVISION).eval().to(self.device)
        self.scale = self.encoder.logit_scale.exp().detach().float()
        self.gain = torch.ones(self.encoder.config.text_config.hidden_size, device=self.device)
        if checkpoint:
            saved = json.loads(Path(checkpoint).read_text())
            if (saved["format"], saved["backbone"], saved["revision"]) != (1, BACKBONE, REVISION):
                raise ValueError("Incompatible ClassyImg checkpoint")
            gain = torch.tensor(saved["gain"], device=self.device)
            if gain.shape != self.gain.shape or not torch.isfinite(gain).all() or (gain <= 0).any():
                raise ValueError("Invalid ClassyImg feature gains")
            self.gain = gain.float()
        self.docling = None

    @torch.no_grad()
    def images(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return F.normalize(self.encoder.get_image_features(**inputs).pooler_output.float())

    @torch.no_grad()
    def labels(self, labels):
        embeddings = []
        for offset in range(0, len(labels), 32):
            prompts = [f"This is a photo of {s.lower()}." for s in labels[offset:offset+32]]
            inputs = self.processor(text=prompts, padding="max_length", max_length=64,
                                    truncation=True, return_tensors="pt").to(self.device)
            embeddings.append(self.encoder.get_text_features(**inputs).pooler_output.float())
        return F.normalize(torch.cat(embeddings))

    @torch.inference_mode()
    def document_text(self, image):
        from transformers import AutoModelForImageTextToText

        dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        if self.docling is None:
            processor = AutoProcessor.from_pretrained(DOCLING, revision=DOCLING_REV)
            model = AutoModelForImageTextToText.from_pretrained(DOCLING, revision=DOCLING_REV, dtype=dtype)
            self.docling = processor, model.eval().to(self.device)
        processor, model = self.docling
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": "<doclang>"}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(self.device, dtype=dtype)
        output = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
        doclang = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return " ".join(re.sub(r"<[^>]*>", " ", doclang).split())

    @torch.inference_mode()
    def classify(self, image, labels, document=False):
        labels = [s.strip() for s in labels]
        if not labels or not all(labels) or len({s.casefold() for s in labels}) != len(labels):
            raise ValueError("Supply unique, nonempty candidate labels")
        visual = F.normalize(self.images([image]) * self.gain)
        logits = (visual @ self.labels(labels).T * self.scale).flatten()
        if document:
            text = self.document_text(image).casefold()
            for i, label in enumerate(labels):
                # A word-boundary match doubles the relative odds of this candidate.
                if re.search(r"(?<!\w)" + re.escape(label.casefold()) + r"(?!\w)", text):
                    logits[i] += 0.69314718
        scores = logits.softmax(dim=0).tolist()
        return sorted(({"label": label, "score": score} for label, score in zip(labels, scores)),
                      key=lambda row: row["score"], reverse=True)
