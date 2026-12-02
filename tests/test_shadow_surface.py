import unittest

import cv2 as cv
import numpy as np

from src.inpainting.surface_reference import continue_texture, recover_platform


class ShadowSurfaceTest(unittest.TestCase):
    def test_dark_tree_band_continues_across_hole(self):
        road = np.full((100, 120, 3), 165, np.uint8)
        cv.line(road, (10, 20), (100, 75), (66, 66, 66), 9)
        hole = np.zeros(road.shape[:2], np.uint8)
        hole[46:56, 42:79] = 255
        observed = road.copy()
        observed[hole > 0] = 35
        flat = road.copy()
        flat[hole > 0] = 165
        result = continue_texture(observed, hole, hole, flat)
        inner_tree = (hole > 0) & (road[:, :, 0] < 80)
        self.assertLess(np.abs(result[inner_tree].astype(float) - road[inner_tree]).mean(), 70)
        self.assertTrue(np.array_equal(flat[hole == 0], result[hole == 0]))

    def test_platform_recovers_connected_penumbra_and_protects_bystanders(self):
        clean = np.full((60, 90, 3), 170, np.uint8)
        source = clean.copy()
        source[17:39, 27:59] = 110
        source[9:18, 72:80] = 95
        person = np.zeros((60, 90), np.uint8)
        person[29:37, 50:57] = 255
        seed = np.zeros_like(person)
        seed[21:35, 30:44] = 255
        valid = np.full_like(person, 255)
        result = recover_platform(source, source, clean, valid, person, seed, seed, 1)
        self.assertGreater(result[26, 51, 0], 155)
        self.assertTrue(np.array_equal(result[person > 0], source[person > 0]))
        self.assertTrue(np.array_equal(result[10:16, 73:78], source[10:16, 73:78]))
        rejected = recover_platform(source, source, clean, np.zeros_like(valid), person, seed, seed, 1)
        self.assertTrue(np.array_equal(rejected, source))
