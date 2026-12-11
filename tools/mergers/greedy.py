import math
from typing import Tuple

from tools.mergers.merger_helper import bbox_union, area
from tools.mergers.merge_queue import GreedyMergeQueue

# ---------------------------------------------
# 1) FLOPs params via β(L)
# ---------------------------------------------
beta = {
    1: 0.35,
    2: 0.55,
    3: 0.75,
    4: 0.88,
    5: 0.95,
    6: 1.00
}

# Thresholds for determining L_R from s_R = sqrt(w*h)
@staticmethod
def __compute_L(s_R):
    if s_R <= 64:
        return 1
    elif s_R <= 120:
        return 2
    elif s_R <= 180:
        return 3
    elif s_R <= 230:
        return 4
    elif s_R <= 270:
        return 5
    else:
        return 6

@staticmethod
def __compute_cost_params(r):
    """Повертає (A_R, L_R, beta(L_R))"""
    x1, y1, x2, y2 = r
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    A = w * h
    s_R = math.sqrt(max(1.0, A))  # avoid sqrt(0)
    L_R = __compute_L(s_R)
    return A, L_R, beta[L_R]

def greedy_roi_merge(rois, tau, image_size: Tuple[int, int], area_ratio_max: float = 100):  # A_union / (A_i + A_j) <= 1.4 => merge ok)
    """
    rois: list of ROIs [(x1,y1,x2,y2), ...]
    tau: threshold (K/c_full), additional launch costs
    area_ratio_max: maximum allowed area inflation ratio
    image_height: original image height (optional, for full-image ROI return)
    image_width: original image width (optional, for full-image ROI return)
    Returns a list of optimal merged ROIs.
    """

    # Clusters represented as a list
    clusters = list(rois)

    # If tau exceeds the canvas area, merge all regions into one ROI
    if clusters:
        min_x1 = min(r[0] for r in clusters)
        min_y1 = min(r[1] for r in clusters)
        max_x2 = max(r[2] for r in clusters)
        max_y2 = max(r[3] for r in clusters)
        canvas_bbox = (min_x1, min_y1, max_x2, max_y2)
        canvas_area = area(canvas_bbox)
        
        image_width, image_height = image_size
        image_area = image_width * image_height
        if tau > image_area:
            # If image dimensions provided, return full image ROI for consistent GPU inference
            return [(0, 0, image_width, image_height)]
        if tau > canvas_area:
            return [canvas_bbox]
    
    params = {}

    def cost_params(rect):
        key = tuple(rect)
        if key not in params:
            params[key] = __compute_cost_params(rect)
        return params[key]

    def score(first, second):
        area_first, _, beta_first = cost_params(first)
        area_second, _, beta_second = cost_params(second)
        union = bbox_union(first, second)
        union_area, _, beta_union = cost_params(union)
        gain = beta_first * area_first + beta_second * area_second - beta_union * union_area
        candidate_area = area(first) + area(second)
        if candidate_area <= 0 or gain <= tau or area(union) / candidate_area > area_ratio_max:
            return None
        return gain, union

    active = list(enumerate(clusters))
    next_id = len(active)
    queue = GreedyMergeQueue()

    def enqueue(first_id, first, second_id, second):
        candidate = score(first, second)
        if candidate is not None:
            queue.add(first_id, second_id, candidate[0], candidate[1])

    for i, (first_id, first) in enumerate(active):
        for second_id, second in active[i + 1:]:
            enqueue(first_id, first, second_id, second)

    while len(active) > 1:
        best = queue.pop_best([group_id for group_id, _ in active])
        if best is None:
            break
        _, first_id, second_id, _, union = best
        active = [(group_id, rect) for group_id, rect in active
                  if group_id not in (first_id, second_id)]
        merged_id = next_id
        next_id += 1
        active.append((merged_id, union))
        for group_id, rect in active[:-1]:
            enqueue(group_id, rect, merged_id, union)

    return [rect for _, rect in active]