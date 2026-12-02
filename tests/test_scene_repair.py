"""Regression checks for visible background fusion and delayed shadow compositing."""
import unittest

import cv2 as cv
import numpy as np

from src.inpainting.observed_background import estimate, sane_transform
from src.inpainting.scene_repair import composite, finish_surface, repair_masks
from src.shadow_detection.observed_shadow import visible_contact


class SceneRepairTest(unittest.TestCase):
    def test_rejects_collapsed_or_mirrored_warps(self):
        self.assertTrue(sane_transform(np.eye(3), 180, 320))
        for scales in ((0.05, 1.0), (-1., 1.), (1., 3.)):
            self.assertFalse(sane_transform(np.diag([*scales, 1.]), 180, 320))

    def test_delayed_shadow_recovers_observed_texture(self):
        image = np.full((32, 32, 3), 140, np.uint8)
        observed = image.copy()
        observed[:, 10:13] = 55  # A dark line that belongs to the platform.
        image[8:22, 8:22] = 70
        mask = np.zeros(image.shape[:2], np.uint8)
        shadow = mask.copy()
        shadow[8:22, 8:22] = 255
        result = composite(image, image, observed, np.full_like(mask, 255),
                           mask, shadow, surface_shadow=True)
        self.assertTrue(np.array_equal(result[shadow > 0], observed[shadow > 0]))
        self.assertTrue(np.array_equal(result[shadow == 0], image[shadow == 0]))

    def test_ground_shadow_with_no_clean_reference(self):
        image = np.full((40, 40, 3), 170, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        shadow = mask.copy()
        shadow[18:22, 6:34] = 255
        image[shadow > 0] = 60
        body, shade, joint = repair_masks(mask, shadow)
        result = composite(image, image, image, mask, body, shade)
        self.assertGreater(result[shadow > 0].mean(), 160)
        self.assertTrue(np.array_equal(result[joint == 0], image[joint == 0]))

    def test_textureless_clip_falls_back_for_every_frame(self):
        frame = np.zeros((30, 40, 3), np.uint8)
        person = np.zeros(frame.shape[:2], np.uint8)
        person[5:12, 8:14] = 255
        outputs = []
        estimate([frame] * 5, [person] * 5, [np.zeros_like(person)] * 5,
                 lambda index, _, valid: outputs.append((index, cv.countNonZero(valid))))
        self.assertEqual(outputs, [(index, 0) for index in range(5)])

    def test_truncated_foot_does_not_start_ground_track(self):
        person = np.zeros((60, 80), np.uint8)
        person[8:, 20:45] = 255
        self.assertFalse(visible_contact(person, person))
        person[-5:] = 0
        self.assertTrue(visible_contact(person, person))
        self.assertFalse(visible_contact(person, np.zeros_like(person)))

    def test_truncated_shoe_fades_into_flat_floor(self):
        original = np.full((80, 96, 3), 125, np.uint8)
        body = np.zeros(original.shape[:2], np.uint8)
        body[10:, 35:63] = 255
        shadow = np.zeros_like(body)
        model = original.copy()
        model[-3:, 39:59] = 60
        result = finish_surface(original, model, body, shadow)
        self.assertGreater(result[-1, 40:58].mean(), 118)
        self.assertTrue(np.array_equal(original[body == 0], result[body == 0]))
