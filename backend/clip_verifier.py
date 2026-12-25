from io import BytesIO
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"

_model = None
_processor = None


def _load_clip():
    global _model, _processor
    if _model is None or _processor is None:
        _processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        _model = CLIPModel.from_pretrained(MODEL_NAME)
        _model.eval()
    return _model, _processor


def verify_image_claim(image_bytes: bytes, claim_text: str) -> dict:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    model, processor = _load_clip()

    inputs = processor(
        text=[claim_text],
        images=image,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        similarity = (image_embeds @ text_embeds.T).item()

    if similarity >= 0.28:
        verdict = "consistent"
        summary = "Image visually aligns with the provided claim."
    elif similarity >= 0.20:
        verdict = "uncertain"
        summary = "Image has partial visual overlap with the claim; manual check recommended."
    else:
        verdict = "mismatch"
        summary = "Image shows low visual alignment with the claim (possible out-of-context image)."

    return {
        "similarity": round(float(similarity), 4),
        "verdict": verdict,
        "summary": summary,
        "model": MODEL_NAME,
    }