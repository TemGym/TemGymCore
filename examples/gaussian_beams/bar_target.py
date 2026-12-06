"""A resolution target of bar groups, drawn in code so that the examples need no image file."""

import numpy as np

BAR_WIDTHS_PX = ((10, 8, 6), (5, 4, 3))
BARS_IN_A_GROUP = 3
MARGIN_PX = 24
SHAPE_PX = (236, 220)


def bar_target():
    """Return a brightness image (rows, columns): 1 where the target is clear, 0 on a bar.

    Each bar width has three upright bars and, below them, three level bars. A bar is five
    widths long. The widths become smaller from left to right, on two lines.
    """
    brightness = np.ones(SHAPE_PX)
    top = MARGIN_PX
    for widths_on_this_line in BAR_WIDTHS_PX:
        left = MARGIN_PX
        for width in widths_on_this_line:
            side = (2 * BARS_IN_A_GROUP - 1) * width
            level_top = top + side + width
            for bar in range(BARS_IN_A_GROUP):
                start = 2 * bar * width
                brightness[top:top + side, left + start:left + start + width] = 0.0
                brightness[level_top + start:level_top + start + width, left:left + side] = 0.0
            left += side + 2 * width
        widest = widths_on_this_line[0]
        top += (4 * BARS_IN_A_GROUP - 1) * widest + 2 * widest
    return brightness
