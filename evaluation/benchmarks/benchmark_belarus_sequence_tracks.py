"""Calibrate mutually compatible sequence hypotheses against the released two-photo search."""
import json
from itertools import product

import numpy as np

from evaluation.belarus import error_summary
from evaluation.benchmark_belarus_sequences import known, load_drives, positions, predictions
from evaluation.train_belarus import distances
from models.belarus_sequence_search import combine_locations, released_settings
from models.belarus_sequence_tracks import propose, tracks
from utils import ROOT

OUTPUT = ROOT / "output/belarus_sequence_tracks"


def score(errors):
    return int(np.sum(errors <= 1000)), -float(np.median(errors)), -float(np.quantile(errors, .9))


def prepare(drives, split, count, settings):
    saved = predictions(None, drives, split)
    baselines = [combine_locations(frames[:2], settings) for frames in saved]
    choices = [(frames[:count], base, tuple(tracks(frames[:count]))) for base, frames in zip(baselines, saved, strict=True)]
    return choices, known(drives), np.asarray([drive[0]["city"] for drive in drives])


def errors(cases, truth, policy):
    locations = [propose(first, base, options, **policy) if policy else base for first, base, options in cases]
    return distances(truth, positions(locations))


def select(cases, truth, cities):
    before = errors(cases, truth, None)
    best, choice = score(before), None
    for radius, bonus, minimum, cap, first in product((180., 350., 650., 1000.), (0., .9, 2.), (0, 1),
                                                     (900., 2300., 5000.), (0., .55, 1.)):
        policy = dict(radius=radius, verified_bonus=bonus, min_verified=minimum, cap=cap, first_weight=first)
        after = errors(cases, truth, policy)
        value = score(after)
        if (value > best and value[1] >= score(before)[1]
                and all((after[cities == city] <= 1000).sum() >= (before[cities == city] <= 1000).sum()
                        for city in np.unique(cities))):
            best, choice = value, policy
    return choice


def compare(cases, truth, cities, settings):
    before, after = (errors(cases, truth, policy) for policy in (None, settings))
    return dict(before=error_summary(before), after=error_summary(after),
                rescued=int(((before > 1000) & (after <= 1000)).sum()),
                lost=int(((before <= 1000) & (after > 1000)).sum()),
                by_city={str(city): dict(before=error_summary(before[cities == city]),
                                         after=error_summary(after[cities == city])) for city in np.unique(cities)})


def main():
    drives = load_drives()
    settings = released_settings()
    if "2" not in settings:
        raise ValueError("The published two-photo baseline is required")
    report = {}
    for n in (2, 3):
        val = prepare(drives["val"], "val", n, settings)
        choice = select(*val)
        independent = prepare(drives["test"], "test", n, settings)
        result = compare(*independent, choice)
        report[n] = dict(settings=choice, validation=compare(*val, choice), independent=result)
        print(n, choice, result["before"]["within"]["1000"], result["after"]["within"]["1000"], flush=True)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
