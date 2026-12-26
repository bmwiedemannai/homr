import unittest

import numpy as np

from homr.layout import _ink, are_joined, regroup_by_system_line
from homr.model import MultiStaff, Staff, StaffPoint

UNIT = 10


def make_staff(top: int, x: int = 100) -> Staff:
    """A staff 40 high from top, its lines 10 apart."""
    ys = [float(top + UNIT * i) for i in range(5)]
    return Staff([StaffPoint(float(x), ys, 0), StaffPoint(float(x + 400), ys, 0)])


class TestSystemLineBesideABracket(unittest.TestCase):
    """are_joined: the piece between two staffs at their left end, 3 units wide."""

    def page(self, bracket: int, line: bool = True, paper: int = 230, ink: int = 20) -> np.ndarray:
        image = np.full((300, 600), paper, np.uint8)
        for top in (50, 150):
            for i in range(5):
                image[top + UNIT * i : top + UNIT * i + 2, 100:500] = ink
        if line:
            image[50:192, 100:102] = ink  # the line that joins the staffs of the system
        if bracket:
            image[40:202, 100 - bracket : 100] = ink
        return image

    def test_thin_line_joins(self) -> None:
        self.assertTrue(are_joined(self.page(0), make_staff(50), make_staff(150)))

    def test_no_line_does_not_join(self) -> None:
        self.assertFalse(are_joined(self.page(0, line=False), make_staff(50), make_staff(150)))

    def test_thick_bracket_joins(self) -> None:
        # the bracket fills more than half of the piece: its median is ink
        self.assertTrue(are_joined(self.page(14), make_staff(50), make_staff(150)))

    def test_piece_of_nothing_but_ink_does_not_join(self) -> None:
        # dark as far as we look to the right: no paper, so no line can be told from it
        image = self.page(15)
        image[40:202, 100:140] = 20
        self.assertFalse(are_joined(image, make_staff(50), make_staff(150)))

    def test_bracket_running_past_the_piece_joins(self) -> None:
        # the staffs were found to start left of the line: bracket and line fill the piece
        # to its right end, the paper begins just after it (Haydn, Peters, p. 59)
        image = self.page(0, line=False)
        image[40:202, 96:118] = 20
        self.assertTrue(are_joined(image, make_staff(50), make_staff(150)))

    def test_bar_wider_than_a_line_does_not_join(self) -> None:
        image = self.page(0, line=False)
        image[40:202, 70:118] = 20  # 4.8 units of ink with paper on both sides: a picture, not a line
        self.assertFalse(are_joined(image, make_staff(50), make_staff(150)))

    def test_colour_and_weak_contrast_brackets_join(self) -> None:
        image = self.page(14)
        self.assertTrue(are_joined(np.stack([image] * 3, axis=2), make_staff(50), make_staff(150)))
        self.assertTrue(are_joined(self.page(14, paper=120, ink=75), make_staff(50), make_staff(150)))

    def test_grey_paper_without_a_line_does_not_join(self) -> None:
        # a photo in the shade: paper darker than 128 is still paper next to its own staff lines
        image = self.page(0, line=False, paper=110, ink=15)
        self.assertFalse(are_joined(image, make_staff(50), make_staff(150)))
        image = self.page(0, line=True, paper=110, ink=15)
        self.assertTrue(are_joined(image, make_staff(50), make_staff(150)))

    def test_empty_piece_between_two_systems_stays_empty(self) -> None:
        # nothing printed: no contrast in the piece and its median is paper
        self.assertEqual(int(_ink(np.full((20, 30), 228, np.uint8)).max()), 0)

    def test_systems_by_their_line(self) -> None:
        image = self.page(14)
        staffs = [MultiStaff([make_staff(50)], []), MultiStaff([make_staff(150)], [])]
        self.assertEqual([len(r.staffs) for r in regroup_by_system_line(image, staffs)], [2])


class TestDarkIsNotALine(unittest.TestCase):
    """Two systems with no line between them stay two systems, whatever else is dark at
    their left end (review of 26 Dec 2026; photos of song books have all of these)."""

    def page(self, paper: object = 230, ink: int = 20, line: bool = False) -> np.ndarray:
        image = np.full((300, 600), float(paper)) if np.isscalar(paper) else np.array(paper, float)
        for top in (50, 150):
            for i in range(5):
                image[top + UNIT * i : top + UNIT * i + 2, 100:500] = ink
        if line:
            image[50:192, 100:102] = ink
        return np.clip(image, 0, 255).astype(np.uint8)

    def joined(self, image: np.ndarray) -> bool:
        return are_joined(image, make_staff(50), make_staff(150))

    def test_shadow_at_the_left_margin(self) -> None:
        xs = np.arange(600)
        for level in (60, 100, 120, 140):
            for edge in (104, 118, 131):  # the shadow ends in the piece, at its end, right of it
                row = np.where(xs < edge, level, np.where(xs > edge + 22, 230, level + (230 - level) * (xs - edge) / 22.0))
                self.assertFalse(self.joined(self.page(np.tile(row, (300, 1)))), (level, edge))

    def test_hard_shadow_edge(self) -> None:
        for edge in (104, 105, 110, 125, 133):  # from the staff start on; left of it see the border test
            row = np.where(np.arange(600) < edge, 90, 230)
            self.assertFalse(self.joined(self.page(np.tile(row, (300, 1)))), edge)

    def test_inverted_scan(self) -> None:
        # white on black: not read as a system line either way, as before
        self.assertFalse(self.joined(255 - self.page()))
        self.assertFalse(self.joined(255 - self.page(line=True)))

    def test_black_scan_border(self) -> None:
        # (a border that ends left of the staff start is ink in a piece of paper to the old rule,
        # which joins there as it always did: not what this class is about)
        for reach in (104, 106, 112, 125):
            image = self.page()
            image[:, :reach] = 0
            self.assertFalse(self.joined(image), reach)

    def test_grey_block_between_the_systems(self) -> None:
        image = self.page()
        image[95:145, 60:140] = 70
        self.assertFalse(self.joined(image))
        image = self.page()
        image[95:145, 40:112] = 70  # ends in the piece, paper on both sides, 7 units wide
        self.assertFalse(self.joined(image))

    def test_a_line_in_the_shade_still_joins(self) -> None:
        # the old rule: the median of the piece is its paper, the line is darker
        row = np.where(np.arange(600) < 140, 110, 230)
        self.assertTrue(self.joined(self.page(np.tile(row, (300, 1)), ink=15, line=True)))
