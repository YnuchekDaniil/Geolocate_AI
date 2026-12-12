"""Reconsider original-gallery matches against the complete geometry evidence."""
import numpy as np

from dataset_builder.dinov2_vlad_retrieval import haversine_m
from models.finetuned_retrieval import verified_position


def dense_match(gallery, original_count, rows, support, point, city, settings):
    threshold, margin, max_move, same_city = settings
    result = verified_position(gallery, rows, support, threshold, margin)
    if result is None:
        return None
    confirmed_city, coordinates, matches = result
    if matches[0] >= original_count:
        return None
    if same_city and confirmed_city != city:
        return None
    if confirmed_city == city and haversine_m(*point, *coordinates) > max_move:
        return None
    return result


def rejects_earlier_match(gallery, rows, support):
    """The full set may no longer support a previously unambiguous point."""
    return verified_position(gallery, rows, support, 16., 4.) is None
