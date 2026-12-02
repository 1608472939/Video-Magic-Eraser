"""Register nearby frames on the receiving surface and transfer locally supported texture."""
import cv2 as cv
import numpy as np

from scripts.integrate_propainter import expand_mask
from src.inpainting.observed_background import align_pair


def match_patch(target_gray, known, samples, bounds, search, *, wide=False):
    """Refine each donor on visible pixels around this patch, ignoring masked donors."""
    x0, y0, x1, y1 = bounds
    height, width = target_gray.shape
    margin = max(11, round(max(height, width) / 26))
    left, top = max(0, x0 - margin), max(0, y0 - margin)
    right, bottom = min(width, x1 + margin), min(height, y1 + margin)
    target = target_gray[top:bottom, left:right].astype(np.float32)
    anchors = known[top:bottom, left:right].astype(np.float32)
    anchor_count = anchors.sum()
    if anchor_count < 35:
        return []
    # Correlation computes squared residuals over just the mutually visible pixels.
    # Center the grey values first to keep squared sums accurate on float32.
    level = target[anchors > 0].mean()
    target -= level
    search_x, search_y = (search * 8, search * 3) if wide else (search, search)
    ax, ay = max(0, left - search_x), max(0, top - search_y)
    bx, by = min(width, right + search_x), min(height, bottom + search_y)
    aligned = []
    for ref, warped, valid, gray in samples:
        vis = valid[ay:by, ax:bx].astype(np.float32)
        src = gray[ay:by, ax:bx].astype(np.float32) - np.float32(level)
        def correlation(image, template):
            return cv.matchTemplate(image, template, cv.TM_CCORR)
        n = correlation(vis, anchors)
        sse = (correlation(src * src * vis, anchors) - 2 * correlation(src * vis, anchors * target)
               + correlation(vis, anchors * target * target))
        errors = np.maximum(sse, 0) / np.maximum(n, 1)
        errors[n < .55 * anchor_count] = np.inf
        row, col = np.unravel_index(errors.argmin(), errors.shape)
        if errors[row, col] > 20**2:
            continue
        dx, dy = ax + col - left, ay + row - top
        region = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        samples_known = (anchors > 0) & valid[top+dy:bottom+dy, left+dx:right+dx]
        delta = (target_gray[top:bottom, left:right].astype(np.int16)
                 - gray[top+dy:bottom+dy, left+dx:right+dx])
        offset = int(np.clip(np.median(delta[samples_known]), -12, 12))
        patch = np.clip(warped[region].astype(np.int16) + offset, 0, 255).astype(np.uint8)
        aligned.append((ref, patch, valid[region], np.sqrt(errors[row, col])))
    return aligned


def ground_reference(index, frames, excluded, search_mask):
    """Return a measured clean patch and a binary multi-view support map."""
    target = frames[index]
    result = target.copy()
    support = np.zeros(target.shape[:2], np.uint8)
    if not search_mask.any():
        return result, support
    refs = (index + offset for offset in (-36, -24, -16, -10, -6, -3, 3, 6, 10, 16, 24, 36))
    samples = [(j, frames[j], excluded[j] == 0, cv.cvtColor(frames[j], cv.COLOR_BGR2GRAY))
               for j in refs if 0 <= j < len(frames)]
    if len(samples) < 2:
        return result, support
    gray = cv.cvtColor(target, cv.COLOR_BGR2GRAY)
    known = (excluded[index] == 0) & (search_mask == 0)
    step = max(20, round(max(gray.shape) / 12))
    h, w = gray.shape
    x, y, width, height = cv.boundingRect(search_mask)
    for y0 in range(y, y + height, step):
        for x0 in range(x, x + width, step):
            y1, x1 = min(h, y0 + step), min(w, x0 + step)
            region = np.s_[y0:y1, x0:x1]
            if not search_mask[region].any():
                continue
            donors = match_patch(gray, known, samples, (x0, y0, x1, y1), max(3, round(step / 7)), wide=True)
            if len(donors) < 2:
                continue
            colors = np.stack([item[1] for item in donors]).astype(np.int16)
            visible = np.stack([item[2] for item in donors])
            # Require independent frames with similar colour; rank groups by their
            # support on the visible boundary to avoid a majority of misaligned frames.
            costs = []
            for k, (ref, _, _, err) in enumerate(donors):
                independent = np.array([abs(item[0] - ref) >= 3 for item in donors])[:, None, None]
                differences = np.abs(colors - colors[k]).mean(axis=3)
                agrees = (differences < 15) & visible & independent
                count = agrees.sum(axis=0)
                cost = err + 12 / (count + 1) + .05 * abs(ref - index)
                costs.append(np.where(visible[k] & (count > 0), cost, 1000))

            best = np.argmin(costs, axis=0)
            good = np.min(costs, axis=0) < 25
            result[region] = np.take_along_axis(colors, best[None, ..., None], axis=0)[0]
            support[region] = (good & (search_mask[region] > 0)).astype(np.uint8) * 255
    return result, support



def continue_texture(original, missing, shade, base):
    """Interpolate across a hole along directions supported by its visible edges."""
    rows, cols = np.where(shade > 0)
    if not len(cols):
        return base
    height, width = missing.shape
    scale = max(1.0, max(height, width) / 320)
    distance = cv.distanceTransform((missing == 0).astype(np.uint8), cv.DIST_L2, 3)
    clean = distance >= 1.8 * scale
    smooth = cv.GaussianBlur(original.astype(np.float32), (0, 0), 1)
    luminance = cv.cvtColor(smooth, cv.COLOR_BGR2GRAY)
    gx = cv.Sobel(luminance, cv.CV_32F, 1, 0, ksize=3) / 8
    gy = cv.Sobel(luminance, cv.CV_32F, 0, 1, ksize=3) / 8
    # Measure the local tree-edge direction on visible pavement only.
    intact = distance > max(3, round(3*scale))
    tensor = [cv.GaussianBlur(term*intact, (0, 0), 8*scale)
              for term in (gx*gx, gx*gy, gy*gy)]
    detail = base.astype(np.float32) - cv.GaussianBlur(base, (0, 0), 1.4)
    radii = np.arange(1, round(24 * scale) + 2)[:, None]
    result = base.copy()
    for start in range(0, len(cols), 2048):
        x, y = cols[start:start+2048], rows[start:start+2048]
        costs, predictions = [], []
        for angle in np.arange(16) * (np.pi / 16):
            colors, lengths, slopes = [], [], []
            for sign in (-1, 1):
                dx, dy = sign * np.cos(angle), sign * np.sin(angle)
                rx = x + np.rint(dx * radii).astype(int)
                ry = y + np.rint(dy * radii).astype(int)
                inside = (rx >= 0) & (rx < width) & (ry >= 0) & (ry < height)
                rx = np.clip(rx, 0, width-1)
                ry = np.clip(ry, 0, height-1)
                visible = inside & clean[ry, rx]
                first = np.argmax(visible, axis=0)
                index = np.arange(len(x))
                ex, ey = rx[first, index], ry[first, index]
                anchor = smooth[ey, ex]
                continuation = smooth[np.clip(ey + round(dy * 3), 0, height-1),
                                      np.clip(ex + round(dx * 3), 0, width-1)]
                colors.append(anchor)
                lengths.append(np.where(visible.any(axis=0), first+1, 1000))
                slopes.append(np.abs(continuation-anchor).mean(axis=1))
            a, b = lengths
            cost = (np.abs(colors[0]-colors[1]).mean(axis=1) + .34*(a+b)/scale
                    + .65*(slopes[0]+slopes[1]))
            tx, ty = np.cos(angle), np.sin(angle)
            xx, xy, yy = (term[y, x] for term in tensor)
            minor = .5 * (xx + yy - np.hypot(xx - yy, 2*xy))
            cost += 28 * np.maximum(0, tx*tx*xx + 2*tx*ty*xy + ty*ty*yy - minor) / (xx + yy + 4)
            cost[(a >= 1000) | (b >= 1000)] = 1000
            costs.append(cost)
            predictions.append((colors[0]*b[:, None]+colors[1]*a[:, None])/(a+b)[:, None])
        costs = np.asarray(costs)
        best = costs.min(axis=0)
        weights = np.exp(-np.minimum(100, (costs-best)/4))
        tone = (np.asarray(predictions)*weights[..., None]).sum(axis=0)/weights.sum(axis=0)[:, None]
        confidence = np.clip((28-best)/15, 0, 1)[:, None]
        color = tone + np.clip(detail[y, x], -6, 6)
        result[y, x] = np.rint(base[y, x]*(1-confidence)+color*confidence).clip(0, 255)
    return result


def continuous_reference(target, known, samples, region):
    """Pick a single locally aligned photograph of each receiving surface."""
    x, y, width, height = cv.boundingRect(region)
    roi = np.s_[y:y+height, x:x+width]
    inside = region[roi] > 0
    donors = match_patch(cv.cvtColor(target, cv.COLOR_BGR2GRAY), known, samples,
                         (x, y, x+width, y+height), 4)
    donors = [item for item in donors if np.mean(item[2][inside]) > .90]
    if len(donors) < 2:
        return None
    colors = np.stack([item[1] for item in donors]).astype(np.int16)
    visible = np.stack([item[2] for item in donors])
    options = []
    for k, (index, _, valid, error) in enumerate(donors):
        independent = np.array([abs(item[0]-index) >= 5 for item in donors])[:, None, None]
        corroborated = (np.abs(colors-colors[k]).mean(axis=3) < 18) & visible & independent
        good = valid & corroborated.any(axis=0)
        cost = error + 20*(1-good[inside].mean()) + 8*(1-valid[inside].mean())
        options.append((cost, k, good))
    cost, k, good = min(options, key=lambda item: item[0])
    if cost >= 24:
        return None
    return roi, donors[k][1], inside & good


def recover_platform(frame, base, measured, valid, body, shade, anchor, scale):
    """Grow around the tracked projection where the surface darkened temporarily."""
    current = cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(np.float32)
    background = cv.cvtColor(measured, cv.COLOR_BGR2GRAY).astype(np.float32)
    change = background-current
    low_frequency = cv.GaussianBlur(change, (0, 0), 1.2)
    delta = measured.astype(np.int16)-frame
    # Requiring a brightness drop across channels suppresses coloured objects.
    evidence = ((valid > 0) & (body == 0) & (low_frequency > 9)
                & (change > np.maximum(7, .06*background))
                & (np.ptp(delta, axis=2) < 21+.6*change))
    closed = cv.morphologyEx(evidence.astype(np.uint8), cv.MORPH_CLOSE,
                             cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    count, labels, stats, _ = cv.connectedComponentsWithStats(closed)
    near = expand_mask(anchor, max(3, round(7*scale))) > 0
    touches = np.bincount(labels[near], minlength=count)
    keep = (stats[:, cv.CC_STAT_AREA] >= max(6, round(3*scale**2))) & (touches >= 4)
    keep[0] = False
    extra = (keep[labels] & (valid > 0)).astype(np.uint8)*255
    mask = expand_mask(extra, max(1, round(scale))) | shade
    # Fade unreliable donor borders without mixing the person back into the image.
    reliability = cv.distanceTransform((valid > 0).astype(np.uint8), cv.DIST_L2, 3)
    alpha = (cv.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.2)
             * np.clip(reliability/3, 0, 1) * (body == 0) * (mask > 0))[..., None]
    proposal = np.rint(base*(1-alpha) + measured*alpha).astype(np.uint8)
    residual = (cv.cvtColor(proposal, cv.COLOR_BGR2GRAY).astype(np.float32)
                - cv.cvtColor(base, cv.COLOR_BGR2GRAY))
    # Only revisit a surface where the first repair still looks too dark.
    strength = np.clip((cv.GaussianBlur(residual, (0, 0), 1.5) - 1) / 6, 0, 1)[..., None]
    return np.rint(base*(1-strength) + proposal*strength).astype(np.uint8)


class ShadowSurfaceRepair:
    def __init__(self, frames, people, shadows, ground_contact):
        self.frames = frames
        self.shadows = shadows
        self.ground = ground_contact
        height, width = shadows[0].shape
        self.scale = max(height, width) / 320
        margin = max(2, round(max(height, width) / (100 if ground_contact else 65)))
        self.excluded = [expand_mask(person | shade, margin)
                         for person, shade in zip(people, shadows)]
        self.references = []
        if not ground_contact and any(shade.any() for shade in shadows):
            sift = cv.SIFT_create(nfeatures=1400, contrastThreshold=.01)
            self.features = [sift.detectAndCompute(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), 255-mask)
                             for frame, mask in zip(frames, self.excluded)]
            self.matcher = cv.BFMatcher()
            self.references = range(0, len(frames), 5)

    def restore(self, index, base, body, shade):
        frame = self.frames[index]
        if self.ground:
            if not shade.any():
                return base
            measured, valid = ground_reference(index, self.frames, self.excluded, shade)
            mask = (shade > 0) & (body == 0)
            alpha = (mask * (valid > 0) * cv.GaussianBlur((valid > 0).astype(np.float32),
                                                          (0, 0), 1.5))[..., None]
            observed = np.rint(base*(1-alpha) + measured*alpha).astype(np.uint8)
            return continue_texture(frame, body | shade, mask, observed)
        if not self.references:
            return base
        seeds = self.shadows[max(0, index-3):index+4]
        anchor = np.bitwise_or.reduce(seeds)
        if not anchor.any():
            return base
        search = expand_mask(anchor, max(8, round(15*self.scale)))
        height, width = body.shape
        samples = []
        for ref in self.references:
            if abs(ref-index) < 8:
                continue
            matrix = align_pair(self.features[ref], self.features[index], width, height, self.matcher)
            if matrix is None:
                continue
            warped = cv.warpPerspective(self.frames[ref], matrix, (width, height))
            valid = cv.warpPerspective(255-self.excluded[ref], matrix, (width, height)) >= 254
            samples.append((ref, warped, valid, cv.cvtColor(warped, cv.COLOR_BGR2GRAY)))
        measured = frame.copy()
        support = np.zeros_like(body)
        known = (self.excluded[index] == 0) & (expand_mask(self.shadows[index], round(6*self.scale)) == 0)
        count, labels = cv.connectedComponents(search)
        for label in range(1, count):
            region = ((labels == label) & (body == 0)).astype(np.uint8)
            if not region.any():
                continue
            patch = continuous_reference(frame, known, samples, region)
            if patch is not None:
                roi, color, good = patch
                measured[roi][good] = color[good]
                support[roi][good] = 255
        return recover_platform(frame, base, measured, support, body, shade, anchor, self.scale)
