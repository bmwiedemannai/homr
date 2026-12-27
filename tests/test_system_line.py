import unittest

import cv2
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


    def test_bracket_strokes_with_white_between_them_join(self) -> None:
        # Peters: two strokes of 0.7 units and the line, 0.1 to 0.2 units of white between
        # them, the staffs found to start a unit left of the line
        image = self.page(0, line=False)
        for first, stop in ((92, 99), (101, 108), (109, 112)):
            image[40:202, first:stop] = 20
        self.assertTrue(are_joined(image, make_staff(50), make_staff(150)))

    def test_bracket_with_a_brace_beside_it_joins(self) -> None:
        # Breitkopf: bracket and line of one unit, a brace left of them which is neither
        # upright nor paper, and paper only a unit further left
        image = self.page(0, line=False)
        image[40:202, 96:109] = 20
        for row in range(40, 202):
            lean = 80 + (row - 40) % 54 // 5
            image[row, lean : lean + 5] = 20
        self.assertTrue(are_joined(image, make_staff(50), make_staff(150)))

    def pictures(self) -> dict[str, np.ndarray]:
        past = self.page(0, line=False)
        past[40:202, 96:118] = 20
        weak = self.page(14, paper=120, ink=75)
        return {"bracket": self.page(14), "weak": weak, "past the piece": past}

    def joined(self, image: np.ndarray, grain: float = 0, seed: int = 0) -> bool:
        if grain:
            image = image + np.random.default_rng(seed).normal(0, grain, image.shape)
        image = np.clip(image, 0, 255).astype(np.uint8)
        return are_joined(image, make_staff(50), make_staff(150))

    def test_brackets_join_in_a_grainy_picture(self) -> None:
        for name, image in self.pictures().items():
            for sigma in (3, 5):
                for seed in range(5):
                    self.assertTrue(self.joined(image, sigma, seed), (name, sigma, seed))

    def test_brackets_join_in_a_blurred_picture(self) -> None:
        for name, image in self.pictures().items():
            if name == "weak":  # its staff lines, blurred, are below MIN_INK_CONTRAST
                continue
            for blur in (1, 2):
                soft = cv2.GaussianBlur(image, (0, 0), blur)
                self.assertTrue(self.joined(soft), (name, blur))
                self.assertTrue(self.joined(soft, 3), (name, blur, "grain"))

    def test_leaning_brackets_join(self) -> None:
        # a page which lies a degree or two askew: the line leans by a pixel or two between
        # the staffs
        for name, image in self.pictures().items():
            for degrees in (-2, -1, 1, 2):
                turn = cv2.getRotationMatrix2D((100, 120), degrees, 1)
                paper = int(image[0, 0])
                askew = cv2.warpAffine(image, turn, (600, 300), borderValue=paper)
                self.assertTrue(self.joined(askew), (name, degrees))
                self.assertTrue(self.joined(askew, 3), (name, degrees, "grain"))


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

    def shadow(self, level: int, edge: int, ramp: int) -> np.ndarray:
        """Shadow of a grey level up to the column edge, rising to the paper over ramp columns."""
        xs = np.arange(600)
        rise = level + (230 - level) * (xs - edge) / ramp
        return np.tile(np.where(xs < edge, level, np.where(xs > edge + ramp, 230, rise)), (300, 1))

    def test_grainy_shadow_edge(self) -> None:
        # the edge of the shadow crosses the cut near the staff start: the grain leaves single
        # dark pixels between lighter ones in nearly every row (review of 27 Dec 2026)
        for seed in range(5):
            grain = np.random.default_rng(seed).normal(0, 3, (300, 600))
            self.assertFalse(self.joined(self.page(self.shadow(120, 118, 60) + grain)), seed)
        shapes = ((60, 118, 200), (60, 125, 200), (60, 140, 120), (80, 118, 120), (80, 125, 120))
        shapes += ((110, 125, 60), (120, 100, 22), (120, 100, 60), (120, 118, 60), (60, 104, 200))
        for level, edge, ramp in shapes:
            for sigma in (3, 5, 8):
                for blur in (0, 1, 2):
                    grain = np.random.default_rng(1).normal(0, 1, (300, 600))
                    if blur:
                        grain = cv2.GaussianBlur(grain, (0, 0), blur)
                        grain /= grain.std()
                    image = self.page(self.shadow(level, edge, ramp) + sigma * grain)
                    self.assertFalse(self.joined(image), (level, edge, ramp, sigma, blur))

    def test_dithered_margin(self) -> None:
        # a 1-bit scan: the dark margin is black and white pixels
        rng = np.random.default_rng(2)
        for share in (0.55, 0.7, 0.9):
            paper = np.full((300, 600), 230.0)
            paper[:, :140] = np.where(rng.random((300, 140)) < share, 0, 255)
            self.assertFalse(self.joined(self.page(paper)), share)

    def test_hatching(self) -> None:
        paper = np.full((300, 600), 230.0)
        paper[:, :140] = np.where(np.arange(140) % 3 < 2, 0, 255)  # two of three columns black
        self.assertFalse(self.joined(self.page(paper)))

    def test_halftone_block_between_the_systems(self) -> None:
        paper = np.full((300, 600), 230.0)
        yy, xx = np.mgrid[0:50, 0:80]
        paper[95:145, 60:140] = np.where((xx + yy) % 4 < 3, 30, 240)
        self.assertFalse(self.joined(self.page(paper)))

    def test_dithered_band_with_paper_on_both_sides(self) -> None:
        # three units wide where a bracket would be: a run in every row, but no column of it
        # is dark from staff to staff
        paper = np.full((300, 600), 230.0)
        paper[:, 88:118] = np.where(np.random.default_rng(3).random((300, 30)) < 0.7, 0, 255)
        self.assertFalse(self.joined(self.page(paper)))
