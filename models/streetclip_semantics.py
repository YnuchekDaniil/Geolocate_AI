"""Country evidence from visible writing, independent of the country hypotheses."""
import torch

# These are positive clues. Ambiguous scripts do not exclude other countries.
SCRIPT_CUES = (
    ("a close-up of a legible sign written in Japanese kana and kanji", ("Japan",)),
    ("a close-up of a legible sign written in Korean Hangul", ("South Korea", "Korea, South", "North Korea", "Korea, North")),
    ("a close-up of a legible sign written in Hebrew", ("Israel",)),
    ("a close-up of a legible sign written in Greek", ("Greece", "Cyprus")),
    ("a close-up of a legible sign written in Thai", ("Thailand",)),
    ("a close-up of a legible sign written in Cyrillic letters",
     ("Belarus", "Russia", "Ukraine", "Bulgaria", "Serbia", "North Macedonia", "Kazakhstan", "Kyrgyzstan", "Mongolia")),
    ("a close-up of a legible sign written in traditional or simplified Chinese",
     ("China", "Taiwan", "Singapore", "Hong Kong", "Macau", "Malaysia")),
    ("a close-up of a legible sign in Latin letters", ()),
    ("a close-up of a legible sign in Arabic script", ()),
    ("a distant street scene without readable writing", ()),
    ("an outdoor view with no sign or text", ()),
)


def script_country_scores(model, query, features, countries, *, cue_features=None):
    """Apply a bounded positive adjustment before selecting the country shortlist."""
    logits = (query @ features.T)[0] * model.logit_scale
    if cue_features is None:
        cue_features = model.script_features()
    cue_logits = (query @ cue_features.T)[0] * model.logit_scale
    values, labels = cue_logits.topk(2)
    winner = int(labels[0])
    recognized = SCRIPT_CUES[winner][1]
    gap = float(values[0] - values[1])
    if recognized and gap >= 0.75 and float(cue_logits.softmax(0)[winner]) >= 0.5:
        # The strongest clue can roughly double a country's unnormalized weight.
        boosts = torch.tensor([country in recognized for country in countries], device=logits.device)
        logits = logits + boosts * min(gap * 0.3, 0.8)
    return logits.softmax(0)
