"""Composite ProPainter, visible background and shadow repair at source resolution."""
import cv2 as cv
import numpy as np

from scripts.integrate_propainter import expand_mask


def repair_masks(person, shadow):
    scale = max(person.shape) / 320
    body = expand_mask(person, max(2, round(4 * scale)))
    shade = expand_mask(shadow, max(1, round(2 * scale)))
    return body, shade, cv.bitwise_or(body, shade)


def composite(original, neural, background, valid, body, shade, *, surface_shadow=False):
    height, width = body.shape
    if not (body.any() or shade.any()):
        return original.copy()

    # Prefer an observed background where at least two source frames agree.
    known = (valid > 0).astype(np.uint8)
    confidence = np.minimum(cv.distanceTransform(known, cv.DIST_L2, 3) / 3, 1)
    alpha = confidence[..., None]
    body_fill = background * alpha + neural[:height, :width] * (1 - alpha)
    result = np.where((body > 0)[..., None], body_fill, original).astype(np.uint8)
    shade_only = (shade > 0) & (body == 0)
    if not shade_only.any():
        return result

    # Restore the person first so spatial interpolation cannot copy shoes into the road.
    spatial = cv.inpaint(result, shade_only.astype(np.uint8) * 255,
                         max(3, round(max(height, width) / 70)), cv.INPAINT_TELEA)
    weight = confidence.copy()
    if not surface_shadow:
        # A ground donor can contain the same moving shadow. Compare it with
        # both the original shadow and the surrounding road before accepting it.
        luminance = cv.cvtColor(original, cv.COLOR_BGR2GRAY).astype(np.float32)
        reference = cv.cvtColor(background, cv.COLOR_BGR2GRAY).astype(np.float32)
        local = cv.cvtColor(spatial, cv.COLOR_BGR2GRAY).astype(np.float32)
        weight *= np.clip((reference - luminance + 3) / 12, 0, 1)
        weight *= np.clip((reference - local + 25) / 22, 0, 1)
    fill = weight[..., None] * background + (1 - weight[..., None]) * spatial
    result[shade_only] = np.rint(fill[shade_only]).clip(0, 255).astype(np.uint8)
    return result


def finish_surface(original, restored, body, shade):
    """Blend the dilated border and match the floor around the lower silhouette."""
    scale = max(body.shape) / 320
    joint = body | shade
    result = restored.copy()
    if body.any():
        _, top, _, height = cv.boundingRect(body)
        smooth = cv.GaussianBlur(restored, (0, 0), 1.3 * scale).astype(float)
        radius = max(4, round(11 * scale))
        for row in range(round(top + .76 * height), top + height):
            xs = np.flatnonzero(body[row])
            if not xs.size:
                continue
            left = np.arange(max(0, xs[0] - radius - 3), xs[0] - 2)
            right = np.arange(xs[-1] + 3, min(body.shape[1], xs[-1] + radius + 4))
            left = left[joint[row, left] == 0]
            right = right[joint[row, right] == 0]
            if min(len(left), len(right)) < 4:
                continue
            low_samples = original[row, left].astype(float)
            high_samples = original[row, right].astype(float)
            low = np.median(low_samples, axis=0)
            high = np.median(high_samples, axis=0)
            spread = max(np.quantile(abs(low_samples - low), .85),
                         np.quantile(abs(high_samples - high), .85))
            # Avoid extrapolating floor colour across a kerb or a textured surface.
            weight = np.clip((12 - spread) / 7, 0, 1) * np.clip((25 - abs(low - high).max()) / 15, 0, 1)
            weight *= np.clip((row - top - .76 * height) / max(1, .1 * height), 0, 1)
            t = ((xs - left.mean()) / (right.mean() - left.mean()))[:, None]
            detail = np.clip(restored[row, xs].astype(float) - smooth[row, xs], -4, 4)
            fill = low + (high - low) * t + detail
            result[row, xs] = np.rint((1 - weight) * restored[row, xs] + weight * fill).clip(0, 255)

        depth = max(4, round(7 * scale))
        if body[-1].any() and len(body) >= 2 * depth:
            # The bottom rows can contain a cut-off shoe with no temporal donor.
            # Extrapolate vertically only where the reconstructed surface is stable.
            reference = result[-2 * depth:-depth].astype(float)
            color = np.median(reference, axis=0)
            spread = np.quantile(abs(reference - color), .85, axis=0).max(axis=1)
            stable = np.clip((12 - spread) / 8, 0, 1)
            for step in range(depth):
                row = len(body) - depth + step
                weight = ((body[row] > 0) * stable * ((step + 1) / depth))[:, None]
                texture = np.clip(result[row].astype(float) - smooth[row], -3, 3)
                result[row] = np.rint(result[row] * (1 - weight) + (color + texture) * weight).clip(0, 255)

    distance = cv.distanceTransform((joint > 0).astype(np.uint8), cv.DIST_L2, 5)
    feather = np.minimum(distance / max(1.0, scale * 2), 1)[..., None]
    return np.rint(original * (1 - feather) + result * feather).astype(np.uint8)
