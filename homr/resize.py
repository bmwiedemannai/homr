import numpy as np
from PIL import Image

from homr.type_definitions import NDArray


PAGE_WIDTH = 1920

# A page with tiny staffs is read again wider (--min-staff-space): so wide that a staff
# space gets this many pixels, which is what most prints have at PAGE_WIDTH,
STAFF_SPACE_OF_WIDE_PAGE = 10.0
# with at most this many pixels in the page (memory and time grow with them).
MAX_PIXELS_OF_WIDE_PAGE = 24_000_000


def wider_page(
    staff_space: float, min_staff_space: float, page: tuple[int, int], input_width: int
) -> tuple[int, str] | None:
    """
    The width to read a page again at, and what decided it. None if the staffs are not
    tiny. The width is the one the page already has where wider gives nothing.

    staff_space: median staff space in pixels of the page as it was read, page: height and
    width of that page, input_width: width of the page in the image the user gave (there
    is no more detail than that).
    """
    if min_staff_space <= 0 or staff_space <= 0 or staff_space >= min_staff_space:
        return None
    height, width = page
    wanted = round(width * STAFF_SPACE_OF_WIDE_PAGE / staff_space)
    in_memory = int((MAX_PIXELS_OF_WIDE_PAGE * width / height) ** 0.5)
    new_width, reason = min(
        (wanted, "staff space"), (input_width, "input width"), (in_memory, "pixel limit")
    )
    return max(new_width, width), reason if new_width > width else reason + ", not wider"


def calc_target_image_size(
    width: int, height: int, target_width: int = PAGE_WIDTH
) -> tuple[int, int]:
    """
    Target a fixed width while preserving aspect ratio.
    """
    if width == target_width:
        return width, height

    ratio = target_width / width
    tar_w = target_width
    tar_h = round(height * ratio)

    return tar_w, tar_h


def resize_image(image_arr: NDArray, target_width: int = PAGE_WIDTH) -> NDArray:
    image = Image.fromarray(image_arr)
    tar_w, tar_h = calc_target_image_size(image.size[0], image.size[1], target_width)
    if tar_w == image_arr.shape[1] and tar_h == image_arr.shape[0]:
        return image_arr
    return np.array(image.resize((tar_w, tar_h)))
