from PIL import ImageOps


def query_views(image):
    """Keep both sides of a street scene and a closer view of its centre."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    size = max(1, round(min(width, height) * 0.80))
    top = (height - size) // 2
    span = width - size
    return [image.crop((left, top, left + size, top + size))
            for left in (round(0.10 * span), span // 2, round(0.90 * span))]
