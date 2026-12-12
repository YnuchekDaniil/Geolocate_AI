"""Use agreement among existing StreetCLIP references to confirm a country."""
from dataclasses import replace
from math import isfinite

# Calibrated by evaluation.benchmark_streetclip_country_confirmation.
MIN_SUPPORT = 0.765
MIN_LEAD = 0.035


def confirm_country(text, original, candidate, strength, gap, threshold, minimum_gap, requirement):
    if (original.method or candidate is None or candidate.country == text.country
            or not isfinite(strength) or not isfinite(gap) or strength < threshold or gap < minimum_gap):
        return original
    label = f"{candidate.city}, {candidate.country}"
    if requirement == "city" and label not in text.alternatives:
        return original
    if requirement == "country" and not any(
        option.rsplit(", ", 1)[-1] == candidate.country for option in text.alternatives
    ):
        return original
    alternatives = dict.fromkeys((f"{original.city}, {original.country}", *original.alternatives))
    alternatives.pop(label, None)
    return replace(candidate, alternatives=tuple(alternatives)[:2], regional_retrieval=True)
