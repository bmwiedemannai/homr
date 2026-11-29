import os
import tempfile
import unittest

import cv2
import numpy as np

from homr.layout import music_ink, write_ink
from homr.model import InputPredictions
from homr.point_mapping import chain, undo_crop, undo_resize


class TestLayoutInk(unittest.TestCase):
    def test_music_ink_is_what_any_class_marked(self) -> None:
        maps = [np.zeros((4, 6), np.uint8) for _ in range(5)]
        for i, class_map in enumerate(maps):
            class_map[0, i] = 1
        blank = np.full((4, 6), 200, np.uint8)
        predictions = InputPredictions(blank, blank, *maps)
        ink = music_ink(predictions)
        self.assertEqual(ink.dtype, np.uint8)
        self.assertEqual(ink[0].tolist(), [255, 255, 255, 255, 255, 0])
        self.assertEqual(int(ink[1:].max()), 0)

    def test_mask_is_written_in_the_size_and_place_of_the_input(self) -> None:
        # the page homr works on: the input image cropped at (30, 10), then halved
        ink = np.zeros((20, 40), np.uint8)
        ink[5, 10:20] = 255  # a piece of a staff line
        to_input = chain(undo_resize((40, 80), ink.shape), undo_crop(30, 10))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "page.ink.png")
            write_ink(path, ink, to_input, (60, 120))
            first = open(path, "rb").read()
            written = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            write_ink(path, ink, to_input, (60, 120))
            self.assertEqual(first, open(path, "rb").read())
        self.assertEqual(written.shape, (60, 120))
        self.assertEqual(written.dtype, np.uint8)
        self.assertEqual(sorted(np.unique(written).tolist()), [0, 255])
        ys, xs = np.nonzero(written)
        self.assertEqual((int(ys.min()), int(ys.max())), (20, 21))
        self.assertEqual((int(xs.min()), int(xs.max())), (50, 69))

    def test_mask_which_reaches_over_the_input_is_cut(self) -> None:
        ink = np.full((10, 10), 255, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "page.ink.png")
            write_ink(path, ink, undo_crop(-4, 95), (100, 50))
            written = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        self.assertEqual(written.shape, (100, 50))
        self.assertEqual(int((written > 0).sum()), 6 * 5)
