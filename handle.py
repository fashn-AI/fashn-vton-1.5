import base64
import io
import os
from fashn_vton import TryOnPipeline
from PIL import Image

def load_image_from_base64(b64_string):
    return Image.open(io.BytesIO(base64.b64decode(b64_string))).convert("RGB")

def image_to_base64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# Initialize pipeline once
pipeline = TryOnPipeline(weights_dir=os.getenv("WEIGHTS_DIR", "./weights"))

def handler(event):
    """
    RunPod handler function.
    Expects event['input'] to be a dict with:
      - 'person_image': base64-encoded image string
      - 'garment_image': base64-encoded image string
      - 'category': string (optional, default 'tops')
      - other pipeline args as needed
    Returns dict with 'image' as base64-encoded PNG.
    """
    inp = event.get("input", {})
    person_b64 = inp["person_image"]
    garment_b64 = inp["garment_image"]
    category = inp.get("category", "tops")
    garment_photo_type = inp.get("garment_photo_type", "model")
    num_samples = inp.get("num_samples", 1)
    num_timesteps = inp.get("num_timesteps", 30)
    guidance_scale = inp.get("guidance_scale", 7.5)
    seed = inp.get("seed", 42)
    segmentation_free = inp.get("segmentation_free", True)

    person = load_image_from_base64(person_b64)
    garment = load_image_from_base64(garment_b64)

    result = pipeline(
        person_image=person,
        garment_image=garment,
        category=category,
        garment_photo_type=garment_photo_type,
        num_samples=num_samples,
        num_timesteps=num_timesteps,
        guidance_scale=guidance_scale,
        seed=seed,
        segmentation_free=segmentation_free,
    )
    out_b64 = image_to_base64(result.images[0])
    return {"image": out_b64}
