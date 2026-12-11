"""Opt-in calibrated ROI merger; default calibrated policy remains linear_tau."""
import logging
from itertools import combinations

from experiments.cost_model_validation.artifacts import load_calibration
from experiments.cost_model_validation.common import file_sha256
from experiments.cost_model_validation.shape_model import MergePolicy, policy_declaration
from .merge_queue import GreedyMergeQueue
from .merger_helper import bbox_union


class CalibratedRoiMerger:
    """Apply calibrated costs, optionally skipping the full candidate trace."""

    def __init__(self, calibration, policies=None, record_decisions=True):
        self.calibration_hash = file_sha256(calibration)
        self.policy = MergePolicy(load_calibration(calibration),policy_declaration({"policies":policies or {}}))
        self.record_decisions = record_decisions
        self.decisions = []
        self.merge_count = 0

    def metadata(self):
        return dict(calibration_sha256=self.calibration_hash,policy_declaration=self.policy.declaration,
                    fallback_counts=dict(self.policy.fallback_counts))

    def __call__(self, rois, image_size=None, effective_shape=None, **_):
        self.decisions = []
        self.merge_count = 0
        clusters = list(rois)
        shape_cache = {}

        def shape_for(rect):
            key = tuple(rect)
            if key not in shape_cache:
                shape_cache[key] = effective_shape(rect)
            return shape_cache[key]

        def evaluate(first, second):
            union = bbox_union(first, second)
            if effective_shape is None:
                shapes = None
                result = self.policy.rectangles(first, second, strict=False)
            else:
                shapes = [shape_for(r) for r in (first, second, union)]
                result = self.policy.predict(shapes, strict=False, exact_shapes=True)
            reason = None
            if result.get("fallback_used"):
                lookup = self.policy.lookup
                if shapes is not None and not all(self.policy.area_models["linear"].is_in_domain(*hw) for hw in shapes):
                    reason = "outside_envelope"
                else:
                    reason = "missing_lookup_entry" if lookup is not None else "missing_lookup_table"
            elif self.policy.declaration["primary"] == "shape_lookup_conservative" and result.get("gain_lcb_s") is None:
                reason = "missing_uncertainty"
                if self.policy.declaration.get("fallback") != "separate":
                    raise ValueError("Conservative lookup requires uncertainty or separate fallback")
                result["fallback_used"] = "separate"
                self.policy.fallback_counts["separate"] += 1
            return union, shapes, reason, result

        if not self.record_decisions:
            active = list(enumerate(clusters))
            next_id = len(active)
            queue = GreedyMergeQueue()

            def enqueue(first_id, first, second_id, second):
                union, _, _, result = evaluate(first, second)
                if result.get("predicted_merge") and result.get("predicted_gain_s") is not None:
                    queue.add(first_id, second_id, result["predicted_gain_s"], union)
                if result.get("fallback_used"):
                    logging.getLogger(__name__).debug(
                        "Calibration fallback %s; counts=%s",
                        result["fallback_used"], dict(self.policy.fallback_counts),
                    )

            for i, (first_id, first) in enumerate(active):
                for second_id, second in active[i + 1:]:
                    enqueue(first_id, first, second_id, second)

            while len(active) > 1:
                best = queue.pop_best([group_id for group_id, _ in active])
                if best is None:
                    break
                _, first_id, second_id, _, union = best
                active = [(group_id, box) for group_id, box in active
                          if group_id not in (first_id, second_id)]
                merged_id = next_id
                next_id += 1
                active.append((merged_id, union))
                self.merge_count += 1
                for group_id, box in active[:-1]:
                    enqueue(group_id, box, merged_id, union)
            return [box for _, box in active]

        while len(clusters)>1:
            best = None
            for i,j in combinations(range(len(clusters)),2):
                union, shapes, reason, result = evaluate(clusters[i], clusters[j])
                self.decisions.append(dict(pair=[i,j], shapes=shapes, reason=reason, **result))
                if result.get("fallback_used"):
                    logging.getLogger(__name__).debug("Calibration fallback %s; counts=%s",result["fallback_used"],dict(self.policy.fallback_counts))
                if result["predicted_merge"] and (best is None or result["predicted_gain_s"]>best[0]):
                    best = (result["predicted_gain_s"],i,j)
            if best is None:
                break
            _,i,j = best
            self.merge_count += 1
            union = bbox_union(clusters[i],clusters[j])
            clusters = [r for k,r in enumerate(clusters) if k not in (i,j)]+[union]
        return clusters
