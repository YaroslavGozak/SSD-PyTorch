"""Incremental max-gain selection for greedy ROI merging.

Group IDs must increase in append order so ID ordering preserves scan tie-breaks.
"""

import heapq
import itertools


class GreedyMergeQueue:
    def __init__(self):
        self._heap = []
        self._sequence = itertools.count()

    def add(self, first_id, second_id, gain, payload):
        first_id, second_id = sorted((first_id, second_id))
        heapq.heappush(
            self._heap,
            (-gain, first_id, second_id, next(self._sequence), payload),
        )

    def pop_best(self, active_order):
        if active_order != sorted(active_order):
            raise ValueError("Merge group IDs must preserve current cluster order")
        active = set(active_order)
        while self._heap:
            entry = heapq.heappop(self._heap)
            if entry[1] in active and entry[2] in active:
                return entry
        return None
