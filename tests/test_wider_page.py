import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from homr import layout, main
from homr.debug import Debug
from homr.model import MultiStaff, Staff, StaffPoint
from homr.point_mapping import undo_resize
from homr.resize import MAX_PIXELS_OF_WIDE_PAGE, calc_target_image_size, resize_image, wider_page
from homr.staff_parsing import prepare_staff_image
from homr.staff_regions import StaffRegions


def _staff(space: float, top: float = 100, x0: int = 100, x1: int = 1800) -> Staff:
    lines = [top + i * space for i in range(5)]
    return Staff([StaffPoint(x, list(lines), 0) for x in range(x0, x1, 20)])


class TestWiderPage(unittest.TestCase):
    def test_only_tiny_staffs_ask_for_a_wider_page(self) -> None:
        page = (2717, 1920)
        self.assertIsNone(wider_page(5.0, 0, page, 5000))  # off
        self.assertIsNone(wider_page(7.5, 7.5, page, 5000))
        self.assertIsNone(wider_page(12.0, 7.5, page, 5000))
        self.assertEqual(wider_page(5.0, 7.5, page, 5000), (3840, "staff space"))

    def test_not_wider_than_the_image_nor_above_the_pixel_limit(self) -> None:
        page = (2717, 1920)
        self.assertEqual(wider_page(5.0, 7.5, page, 2500), (2500, "input width"))
        self.assertEqual(wider_page(5.0, 7.5, page, 1200), (1920, "input width, not wider"))
        width, reason = wider_page(2.0, 7.5, page, 9999) or (0, "")
        self.assertEqual(reason, "pixel limit")
        tar_w, tar_h = calc_target_image_size(page[1], page[0], width)
        self.assertLessEqual(tar_w * tar_h, MAX_PIXELS_OF_WIDE_PAGE * 1.001)
        self.assertGreater(tar_w * tar_h, MAX_PIXELS_OF_WIDE_PAGE * 0.99)

    def test_pages_are_1920_wide_unless_told(self) -> None:
        image = np.full((300, 200, 3), 255, np.uint8)
        self.assertEqual(resize_image(image).shape, (2880, 1920, 3))
        self.assertEqual(resize_image(image, 400).shape, (600, 400, 3))


class TestReadWider(unittest.TestCase):
    def setUp(self) -> None:
        self.debug = Debug(np.zeros((2, 2), np.uint8), "page.png", False)
        self.debug.page_input_width = 5000
        self.config = SimpleNamespace(min_staff_space=7.5)

    def _read(self, space: float, **detect: object) -> tuple[object, mock.Mock]:
        with mock.patch("homr.main.detect_staffs_in_image", **detect) as again:
            result = main._read_wider(
                "page.png", self.config, self.debug, [_staff(space)], (2717, 1920)  # type: ignore
            )
        return result, again

    def test_ordinary_page_is_left_alone(self) -> None:
        result, again = self._read(12.0)
        self.assertIsNone(result)
        again.assert_not_called()
        self.assertIsNone(self.debug.page_width)

    def test_tiny_staffs_are_read_again_and_the_layout_says_so(self) -> None:
        wide = Debug(np.zeros((2, 2), np.uint8), "page.png", False)
        found = ([], None, wide, None, 0, None)
        result, again = self._read(5.0, return_value=found)
        self.assertIs(result, found)
        again.assert_called_once_with("page.png", self.config, 3840)
        report = {"first": 1920, "width": 3840, "staff_space": 5.0, "reason": "staff space"}
        self.assertEqual(wide.page_width, report)
        written = layout.describe([], [], [], None, None, wide.page_width)
        self.assertEqual(written["page_width"], report)
        self.assertNotIn("page_width", layout.describe([], [], [], None))

    def test_first_reading_stays_where_the_wider_page_gives_none(self) -> None:
        result, _ = self._read(5.0, side_effect=Exception("No staffs found"))
        self.assertIsNone(result)
        assert self.debug.page_width is not None
        self.assertEqual(self.debug.page_width["width"], 1920)
        self.assertEqual(self.debug.page_width["reason"], "nothing found on the wider page")

    def test_layout_is_in_pixels_of_the_image_at_any_width(self) -> None:
        # the same staff on the page at 1920 and at 3840 lies at one place of the image
        for scale in (1, 2):
            row = MultiStaff([_staff(5.0 * scale, 100 * scale, 100 * scale, 1800 * scale)], [])
            to_input = undo_resize((7017, 4959), (2717 * scale, 1920 * scale))
            lines = layout.describe([[row]], ["page.musicxml"], [], to_input)
            staff = lines["systems"][0]["staffs"][0]  # type: ignore[index]
            self.assertEqual(staff["lines"][0][0], [258, 258])
            self.assertAlmostEqual(staff["space"], 13, delta=0.3)


class TestStaffImageOfAWidePage(unittest.TestCase):
    def test_no_staff_line_is_skipped(self) -> None:
        page = np.full((600, 3840), 255, np.uint8)
        staff = _staff(10.0, 200, 100, 3740)
        for y in staff.grid[0].y:
            page[int(y), 100:3740] = 0  # one pixel thick
        rows = []
        for by_area in (False, True):
            debug = Debug(page, "page.png", False)
            image, _, _ = prepare_staff_image(
                debug, 0, staff, page, StaffRegions([MultiStaff([staff], [])]), by_area
            )
            ink = 255 - image[:, 300:900].astype(float).mean(axis=1)
            rows.append(sorted(ink)[-5:])
        self.assertGreater(min(rows[1]), 40)  # all five lines are there
        self.assertGreater(min(rows[1]), 2 * min(rows[0]))
