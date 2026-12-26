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

    def test_piece_of_nothing_but_ink_joins(self) -> None:
        image = self.page(15)
        image[40:202, 100:116] = 20
        self.assertTrue(are_joined(image, make_staff(50), make_staff(150)))

    def test_grey_paper_without_a_line_does_not_join(self) -> None:
        # a photo in the shade: paper darker than 128 is still paper next to its own staff lines
        image = self.page(0, line=False, paper=110, ink=15)
        self.assertFalse(are_joined(image, make_staff(50), make_staff(150)))
        image = self.page(0, line=True, paper=110, ink=15)
        self.assertTrue(are_joined(image, make_staff(50), make_staff(150)))

    def test_empty_piece_between_two_systems_stays_empty(self) -> None:
        # nothing printed: no contrast in the piece and its median is paper
        self.assertEqual(int(_ink(np.full((20, 30), 228, np.uint8), self.page(0)[50:91, 100:180]).max()), 0)
        self.assertEqual(int(_ink(np.full((20, 30), 228, np.uint8)).max()), 0)

    def test_systems_by_their_line(self) -> None:
        image = self.page(14)
        staffs = [MultiStaff([make_staff(50)], []), MultiStaff([make_staff(150)], [])]
        self.assertEqual([len(r.staffs) for r in regroup_by_system_line(image, staffs)], [2])
