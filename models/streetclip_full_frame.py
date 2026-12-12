"""Use the same StreetCLIP weights to compare the center crop and full scene."""
from dataclasses import replace

from PIL import Image, ImageOps

def full_frame(image):
    photo = image.convert("RGB")
    photo.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    size = max(photo.size)
    if photo.width == photo.height:
        return photo
    # Match the model's approximate mean RGB per channel so borders have little signal.
    return ImageOps.pad(photo, (size, size), color=(123, 117, 104))


def consensus(original, padded, pooled):
    if original.method or original.country == "Belarus":
        return original
    proposal = pooled.city, pooled.country
    if proposal != (padded.city, padded.country) or proposal == (original.city, original.country):
        return original
    alternatives = dict.fromkeys((f"{original.city}, {original.country}", *original.alternatives))
    alternatives.pop(f"{pooled.city}, {pooled.country}", None)
    return replace(pooled, alternatives=tuple(alternatives)[:2])
