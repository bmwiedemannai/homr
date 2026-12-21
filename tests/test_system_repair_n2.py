import unittest

import numpy as np

from homr.debug import Debug
from homr.model import MultiStaff, Staff, StaffPoint
from homr.system_repair import (
    join_pieces_of_staffs,
    lost_lower_staffs,
    repair_systems,
    split_braced_staffs,
)
from homr.transformer.vocabulary import EncodedSymbol


def staff(top: float, x0: float = 0, x1: float = 1000, unit: float = 10) -> Staff:
    return Staff(
        [StaffPoint(x, [top + i * unit for i in range(5)], 0.0) for x in range(int(x0), int(x1) + 1, 50)]
    )


def system(tops: list[float]) -> MultiStaff:
    return MultiStaff([staff(t) for t in tops], [])


class TestSplitBracedStaffs(unittest.TestCase):
    def test_large_system_is_split(self) -> None:
        row = system([100 * i for i in range(8)])
        braced = MultiStaff([row.staffs[0].merge(row.staffs[1]), *row.staffs[2:]], [])
        result = split_braced_staffs([braced], 7)
        self.assertEqual([len(r.staffs) for r in result], [8])
        self.assertFalse(any(s.is_grandstaff for s in result[0].staffs))
        self.assertEqual([s.min_y for s in result[0].staffs], [100 * i for i in range(8)])

    def test_small_system_and_default_keep_grand_staffs(self) -> None:
        row = system([0, 100, 200])
        braced = MultiStaff([row.staffs[0].merge(row.staffs[1]), row.staffs[2]], [])
        self.assertIs(split_braced_staffs([braced], 7)[0], braced)
        big = MultiStaff([braced.staffs[0], *system([200 + 100 * i for i in range(8)]).staffs], [])
        self.assertIs(split_braced_staffs([big], 0)[0], big)


class TestLostLowerStaffs(unittest.TestCase):
    def test_grand_staff_without_lower_symbols_is_lost(self) -> None:
        row = system([100 * i for i in range(8)])
        braced = MultiStaff([row.staffs[0].merge(row.staffs[1]), *row.staffs[2:]], [])
        upper = [EncodedSymbol("clef_G2", position="upper")]
        both = [*upper, EncodedSymbol("chord"), EncodedSymbol("clef_G2", position="lower")]
        others = [upper] * 6
        self.assertTrue(lost_lower_staffs([braced], [upper, *others], 7))
        self.assertFalse(lost_lower_staffs([braced], [both, *others], 7))
        self.assertFalse(lost_lower_staffs([braced], [upper, *others], 0))
        self.assertFalse(lost_lower_staffs([braced], [upper, *others], 9))
        newline = [EncodedSymbol("newline")]
        two = [*both, *newline, *upper, *newline]
        self.assertTrue(lost_lower_staffs([braced, braced], [two, *others], 7))


class TestJoinPiecesOfStaffs(unittest.TestCase):
    def test_piece_beside_a_staff_is_joined(self) -> None:
        rows = [system([0, 100]), MultiStaff([staff(100, 1100, 1300)], []), system([300])]
        rows[0].staffs[1] = staff(100, 0, 1000)
        result = join_pieces_of_staffs(rows)
        self.assertEqual([len(r.staffs) for r in result], [2, 1])
        self.assertEqual((result[0].staffs[1].min_x, result[0].staffs[1].max_x), (0, 1300))

    def test_staff_of_another_row_is_kept(self) -> None:
        rows = [system([0]), MultiStaff([staff(100, 1100, 1300)], [])]
        self.assertEqual([len(r.staffs) for r in join_pieces_of_staffs(rows)], [1, 1])

    def test_repair_systems_joins_unless_legacy(self) -> None:
        def rows() -> list[MultiStaff]:
            result = [system([0, 100]), MultiStaff([staff(100, 1100, 1300)], [])]
            result[0].staffs[1] = staff(100, 0, 1000)
            return result

        debug = Debug(np.zeros((10, 10, 3), dtype=np.uint8), "page.png", False)
        joined = repair_systems(debug, rows())
        self.assertEqual((joined[0].staffs[1].min_x, joined[0].staffs[1].max_x), (0, 1300))
        legacy = repair_systems(debug, rows(), join_pieces=False)
        self.assertEqual(max(s.max_x for r in legacy for s in r.staffs if s.min_x == 0), 1000)


if __name__ == "__main__":
    unittest.main()
