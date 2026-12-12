"""Suppress visually generic references using other streets from the same city."""
import numpy as np

from models.belarus_spatial_ranking import hypotheses, stream
from models.dense_belarus import distance_matrix_m


def estimate(base, index, coordinates, city, original, corrected, radius, balance):
    streams = tuple(stream(index, coordinates, values, city) for values in (original, corrected))
    points, signals = hypotheses(base, streams, radius)
    if len(points) < 2:
        return base, 0., 0, 0.
    mass = signals[:, :2]
    votes = (1 - balance) * mass[:, 0] + balance * mass[:, 1]
    winner = int(votes.argmax())
    improvement = votes[winner] - votes[0]
    corrected_support = int(np.rint(np.expm1(signals[winner, 3])))
    shift = distance_matrix_m(points[[0, winner]])[0, 1]
    return points[winner], float(improvement), corrected_support, float(shift)
