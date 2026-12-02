"""Reconstruct visible surfaces from registered frames in the same uploaded clip."""
import cv2 as cv
import numpy as np

from scripts.integrate_propainter import expand_mask


def sane_transform(matrix, width, height):
    # A high RANSAC inlier count on one tree does not constrain the road.
    x, y = np.meshgrid(np.linspace(0, width - 1, 4), np.linspace(0, height - 1, 4))
    grid = np.stack((x, y), axis=-1).astype(np.float32).reshape(-1, 1, 2)
    mapped = cv.perspectiveTransform(grid, matrix)
    dx = cv.perspectiveTransform(grid + np.array([1, 0], np.float32), matrix) - mapped
    dy = cv.perspectiveTransform(grid + np.array([0, 1], np.float32), matrix) - mapped
    jacobian = np.stack((dx[:, 0], dy[:, 0]), axis=-1)
    if not np.isfinite(jacobian).all() or (np.linalg.det(jacobian) <= 0).any():
        return False
    scales = np.linalg.svd(jacobian, compute_uv=False)
    return scales.min() >= 0.65 and scales.max() <= 1.55


def align_pair(source, target, width, height, matcher):
    source_points, source_features = source
    target_points, target_features = target
    if source_features is None or target_features is None:
        return None
    if min(len(source_features), len(target_features)) < 10:
        return None
    matches = matcher.knnMatch(source_features, target_features, k=2)
    pairs = [m for m, n in matches if m.distance < 0.73 * n.distance]
    if len(pairs) < 10:
        return None
    source_xy = np.float32([source_points[m.queryIdx].pt for m in pairs])
    target_xy = np.float32([target_points[m.trainIdx].pt for m in pairs])
    scale = max(width, height) / 320
    affine, voters = cv.estimateAffinePartial2D(source_xy, target_xy, ransacReprojThreshold=2 * scale)
    projective, support = cv.findHomography(source_xy, target_xy, cv.RANSAC, 1.8 * scale)
    options = []
    if affine is not None:
        options.append((np.vstack((affine, [0, 0, 1])), voters, 1.04))
    if projective is not None:
        options.append((projective, support, 1.0))
    best, score = None, 0
    for matrix, inliers, preference in options:
        count = int(inliers.sum())
        if count < max(10, 0.40 * len(pairs)) or not sane_transform(matrix, width, height):
            continue
        points = target_xy[inliers.ravel().astype(bool)]
        if cv.contourArea(cv.convexHull(points)) < 0.025 * width * height:
            continue
        if count > score:
            best, score = matrix, count * preference
    return best


def coherent_patches(target, blocked, samples, visible, center, trusted, result):
    """Choose a continuous patch when one donor agrees inside and around a hole."""
    radius = max(3, round(max(blocked.shape) * 0.027))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    count, labels, stats, _ = cv.connectedComponentsWithStats(blocked)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < 18:
            continue
        roi = np.s_[max(0, y-radius):y+height+radius, max(0, x-radius):x+width+radius]
        inside = labels[roi] == label
        ring = (cv.dilate(inside.astype(np.uint8), kernel) > 0) & (blocked[roi] == 0)
        if ring.sum() < 24 or trusted[roi][inside].mean() < 0.70:
            continue
        choices = []
        for index, sample in enumerate(samples):
            use = inside & visible[index][roi] & trusted[roi]
            edge = ring & visible[index][roi]
            coverage = use.sum() / area
            if coverage < 0.75 or edge.sum() < 0.70 * ring.sum():
                continue
            patch = sample[roi].astype(np.int16)
            boundary_error = np.abs(patch[edge] - target[roi][edge]).mean(axis=1)
            interior_error = np.abs(patch[use] - center[roi][use]).mean(axis=1)
            cost = (np.minimum(boundary_error, 50).mean()
                    + 0.6 * np.minimum(interior_error, 40).mean() + 12 * (1 - coverage))
            if cost < 20:
                choices.append((cost, index))
        if choices:
            _, index = min(choices)
            patch = samples[index][roi]
            error = np.abs(patch.astype(np.int16) - center[roi]).mean(axis=2)
            agreement = np.clip((40 - cv.GaussianBlur(error, (0, 0), 2)) / 25, 0, 1)
            weight = (agreement * visible[index][roi] * trusted[roi] * inside)[..., None]
            result[roi] = np.rint(result[roi] * (1 - weight) + patch * weight).astype(np.uint8)
    return result


def estimate(frames, people, shadows, save):
    """Supply the caller with each frame's BGR background and confidence mask."""
    height, width = people[0].shape
    shape = (width, height)
    margin = max(2, round(5 * max(shape) / 320))
    blocked = [expand_mask(person | shade, margin) for person, shade in zip(people, shadows)]
    sift = cv.SIFT_create(nfeatures=1000, contrastThreshold=0.018)
    features = [sift.detectAndCompute(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), 255 - mask)
                for frame, mask in zip(frames, blocked)]
    matcher = cv.BFMatcher()
    keyframes = set(np.linspace(0, len(frames) - 1, min(13, len(frames)), dtype=int))
    for index, target in enumerate(frames):
        samples, visible = [], []
        refs = keyframes | {index + offset for offset in (-12, -6, -3, 3, 6, 12)}
        for ref in sorted(refs):
            if not 0 <= ref < len(frames) or abs(index - ref) < 3 or not blocked[index].any():
                continue
            matrix = align_pair(features[ref], features[index], width, height, matcher)
            if matrix is None:
                continue
            valid = cv.warpPerspective(255 - blocked[ref], matrix, shape) >= 254
            known = valid & (blocked[index] == 0)
            sampled = known[::4, ::4]
            if known.sum() < 0.08 * width * height or not sampled.any():
                continue
            warped = cv.warpPerspective(frames[ref], matrix, shape)
            delta = target[::4, ::4].astype(np.int16) - warped[::4, ::4]
            offset = np.clip(np.median(delta[sampled], axis=0), -15, 15).astype(np.int16)
            samples.append(np.clip(warped + offset, 0, 255).astype(np.uint8))
            visible.append(valid)
        if len(samples) < 2:
            save(index, target, np.zeros_like(blocked[index]))
            continue
        stack = np.stack(samples)
        available = np.stack(visible)
        count = available.sum(axis=0)
        ordered = np.sort(np.where(available[..., None], stack.astype(np.uint16), 256), axis=0)
        center = np.take_along_axis(ordered, (count // 2)[None, ..., None], axis=0)[0].astype(np.int16)
        errors = np.abs(stack.astype(np.int16) - center).mean(axis=3)
        errors[~available] = 1000
        support = (errors < 22).sum(axis=0)
        trusted = (support >= 2) & (support >= 0.40 * count)
        closest = np.argmin(errors, axis=0)
        result = np.take_along_axis(stack, closest[None, ..., None], axis=0)[0]
        result = coherent_patches(target, blocked[index], stack, available, center, trusted, result)
        save(index, result, trusted.astype(np.uint8) * 255)
