import unittest
from unittest import mock

from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_parsing import _calculate_region
from homr.staff_regions import StaffRegions
from homr.system_repair import read_section

UNIT = 10


def make_staff(top: int, x: int = 100) -> Staff:
    """A staff 40 high from top, its lines 10 apart."""
    ys = [float(top + UNIT * i) for i in range(5)]
    return Staff([StaffPoint(float(x), ys, 0), StaffPoint(float(x + 400), ys, 0)])


class TestSplitBracePairIsReadFromItsOwnStrip(unittest.TestCase):
    def test_second_reading_is_limited_by_the_rows_as_read(self) -> None:
        # a system of seven staffs, the two in the middle joined by a brace (two violins)
        singles = [make_staff(100 * i) for i in (0, 1, 2, 5, 6)]
        pair = make_staff(300).merge(make_staff(400))
        row = MultiStaff([*singles, pair], [])
        sections = [[row]]
        strips: list[list[tuple[Staff, int, int]]] = []

        def read(rows: list[MultiStaff], page_rows: list[MultiStaff]) -> list[list]:  # type: ignore[type-arg]
            regions = StaffRegions(page_rows)
            strips.append(
                [
                    (staff, *(int(v) for v in _calculate_region(staff, regions)[[1, 3]]))
                    for r in rows
                    for staff in r.staffs
                ]
            )
            return [[] for _ in rows[0].staffs]

        with mock.patch("homr.system_repair.lost_lower_staffs", side_effect=[True]):
            voices = read_section(sections, 0, [row], read, 7)
        self.assertEqual(len(voices), 7)
        self.assertEqual([len(r.staffs) for r in sections[0]], [7])  # the pair is two staffs now
        self.assertEqual(len(strips), 2)
        for staff, top, bottom in strips[1]:
            # the image of every staff holds the staff itself; with the unsplit pair among the
            # rows of the page the upper half got 260..300 and the lower half 440..480
            self.assertLessEqual(top, staff.min_y)
            self.assertGreaterEqual(bottom, staff.max_y)
        upper, lower = (s for s in strips[1] if s[0].min_y in (300.0, 400.0))
        self.assertEqual((upper[1], upper[2], lower[1], lower[2]), (260, 380, 360, 480))

    def test_section_that_lost_nothing_is_read_once(self) -> None:
        row = MultiStaff([make_staff(100 * i) for i in range(3)], [])
        sections = [[row]]
        calls = []

        def read(rows: list[MultiStaff], page_rows: list[MultiStaff]) -> list[list]:  # type: ignore[type-arg]
            calls.append((rows, page_rows))
            return [[], [], []]

        read_section(sections, 0, [row], read, 7)
        self.assertEqual(len(calls), 1)
        self.assertIs(sections[0][0], row)
