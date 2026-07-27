"""
Drawing the mat, once, for two output formats.

The mat is built into a small display list of millimetre-space primitives, which is then
handed to a PDF backend (the thing you print) and a raster backend (a preview, and a
synthetic detector input for work that happens before the mat is physically printed). Doing
it this way means the placement arithmetic exists once: the PNG cannot drift away from the
PDF, because neither of them owns any geometry.

Everything here is in mat coordinates, as defined in :mod:`mat_layout`: millimetres, origin
at the top-left of the sheet, y down.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from . import pdf_canvas
from .mat_layout import MatLayout, Rectangle

# cv2.aruco renders one ring of border bits around the pattern by default, and that ring is
# part of the marker: it is inside the square whose side is marker_size_mm.
_BORDER_BITS = 1

_MILLIMETRES_PER_INCH = 25.4

# How the legend sits inside the left-hand strip.
_LEGEND_PADDING_MM = 2.0
_CALIBRATION_TICK_MM = 7.0
_CALIBRATION_LINE_WIDTH_MM = 0.4
_LABEL_GAP_MM = 4.0
_LABEL_LINE_HEIGHT_MM = 3.6

# cv2.putText's Hershey font is about this many pixels tall at font scale 1.0. Only used to
# turn a point size into a scale for the preview, where approximate is good enough.
_RASTER_FONT = cv2.FONT_HERSHEY_SIMPLEX
_HERSHEY_CAP_HEIGHT_PX = 22.0


@dataclass(frozen=True)
class MatStyle:
    """Everything about the mat that is a colour, a line weight or an on/off switch."""

    paper_colour: tuple[int, int, int]
    field_colour: tuple[int, int, int]
    quiet_zone_colour: tuple[int, int, int]
    marker_colour: tuple[int, int, int]
    card_slot_colour: tuple[int, int, int]
    legend_colour: tuple[int, int, int]
    card_slot_line_width_mm: float
    draw_card_slots: bool
    draw_legend: bool
    calibration_length_mm: float
    legend_text_size_pt: float


@dataclass(frozen=True)
class FilledRectangle:
    rectangle: Rectangle
    colour: tuple[int, int, int]


@dataclass(frozen=True)
class OutlinedRectangle:
    rectangle: Rectangle
    colour: tuple[int, int, int]
    line_width_mm: float


@dataclass(frozen=True)
class Segment:
    start_x_mm: float
    start_y_mm: float
    end_x_mm: float
    end_y_mm: float
    colour: tuple[int, int, int]
    line_width_mm: float


@dataclass(frozen=True)
class Label:
    x_mm: float
    baseline_y_mm: float
    text: str
    colour: tuple[int, int, int]
    size_pt: float
    # Width the text has to stay inside. The raster backend shrinks to fit, because its
    # Hershey glyphs are far wider than the PDF's Helvetica at the same cap height, and text
    # spilling out of the legend strip would run over the card area.
    max_width_mm: float


Primitive = FilledRectangle | OutlinedRectangle | Segment | Label


def build_display_list(layout: MatLayout, style: MatStyle) -> list[Primitive]:
    """Turn a layout plus a style into the ordered list of things to draw."""
    primitives: list[Primitive] = [
        FilledRectangle(rectangle=layout.page, colour=style.paper_colour),
        FilledRectangle(rectangle=layout.field, colour=style.field_colour),
    ]

    if style.draw_card_slots:
        primitives += [
            OutlinedRectangle(
                rectangle=slot,
                colour=style.card_slot_colour,
                line_width_mm=style.card_slot_line_width_mm,
            )
            for slot in layout.card_slots
        ]

    if style.draw_legend:
        primitives += _legend(layout=layout, style=style)

    # Markers go on last so that nothing can be painted over them.
    for marker in layout.markers:
        primitives.append(FilledRectangle(rectangle=marker.quiet_zone, colour=style.quiet_zone_colour))
        primitives += _marker_primitives(
            square=marker.square,
            cells=marker_cells(dictionary_name=layout.dictionary_name, marker_id=marker.id),
            marker_colour=style.marker_colour,
            background_colour=style.quiet_zone_colour,
        )

    return primitives


def aruco_dictionary(name: str) -> cv2.aruco.Dictionary:
    """Look up a predefined ArUco dictionary by its ``cv2.aruco`` constant name."""
    if not name.startswith('DICT_') or not hasattr(cv2.aruco, name):
        available = sorted(entry for entry in dir(cv2.aruco) if entry.startswith('DICT_'))
        raise ValueError(f'Unknown ArUco dictionary "{name}". Available: {available}.')

    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def marker_cells(dictionary_name: str, marker_id: int) -> np.ndarray:
    """
    The marker's black/white cell grid, True where a cell is black.

    Taken straight from OpenCV rather than from the dictionary's raw bytes, so what gets
    printed is by construction what ``cv2.aruco.detectMarkers`` expects to see.
    """
    dictionary = aruco_dictionary(dictionary_name)
    marker_count = int(dictionary.bytesList.shape[0])
    if not 0 <= marker_id < marker_count:
        raise ValueError(
            f'Marker id {marker_id} is outside {dictionary_name}, which holds ids 0 to {marker_count - 1}.'
        )

    side_cells = int(dictionary.markerSize) + 2 * _BORDER_BITS
    image = dictionary.generateImageMarker(marker_id, side_cells)

    return image == 0


def render_pdf(layout: MatLayout, style: MatStyle) -> pdf_canvas.PdfCanvas:
    """Draw the mat onto a PDF canvas sized to the sheet in real millimetres."""
    canvas = pdf_canvas.PdfCanvas(
        width_mm=layout.page.width_mm,
        height_mm=layout.page.height_mm,
    )
    for primitive in build_display_list(layout=layout, style=style):
        if isinstance(primitive, FilledRectangle):
            canvas.fill_rectangle(
                x_mm=primitive.rectangle.x_mm,
                y_mm=primitive.rectangle.y_mm,
                width_mm=primitive.rectangle.width_mm,
                height_mm=primitive.rectangle.height_mm,
                colour=primitive.colour,
            )
        elif isinstance(primitive, OutlinedRectangle):
            canvas.stroke_rectangle(
                x_mm=primitive.rectangle.x_mm,
                y_mm=primitive.rectangle.y_mm,
                width_mm=primitive.rectangle.width_mm,
                height_mm=primitive.rectangle.height_mm,
                colour=primitive.colour,
                line_width_mm=primitive.line_width_mm,
            )
        elif isinstance(primitive, Segment):
            canvas.line(
                start_x_mm=primitive.start_x_mm,
                start_y_mm=primitive.start_y_mm,
                end_x_mm=primitive.end_x_mm,
                end_y_mm=primitive.end_y_mm,
                colour=primitive.colour,
                line_width_mm=primitive.line_width_mm,
            )
        else:
            canvas.text(
                x_mm=primitive.x_mm,
                y_mm=primitive.baseline_y_mm,
                text=primitive.text,
                colour=primitive.colour,
                size_pt=primitive.size_pt,
            )

    return canvas


def render_image(layout: MatLayout, style: MatStyle, dots_per_inch: float) -> np.ndarray:
    """
    Draw the mat into a BGR image, ready for ``cv2.imwrite``.

    This is a preview and a development aid, not the thing to print: a raster image carries
    no physical size that a print dialog will honour. It is genuinely useful as a synthetic
    input for the detector though, since the mat can be exercised in software before anyone
    has been near a printer.
    """
    if dots_per_inch <= 0:
        raise ValueError(f'dots_per_inch must be positive, got {dots_per_inch}.')

    pixels_per_mm = dots_per_inch / _MILLIMETRES_PER_INCH
    image = np.zeros(
        (
            _to_pixels(layout.page.height_mm, pixels_per_mm),
            _to_pixels(layout.page.width_mm, pixels_per_mm),
            3,
        ),
        dtype=np.uint8,
    )

    for primitive in build_display_list(layout=layout, style=style):
        if isinstance(primitive, FilledRectangle):
            _fill_pixels(
                image=image,
                rectangle=primitive.rectangle,
                colour=primitive.colour,
                pixels_per_mm=pixels_per_mm,
            )
        elif isinstance(primitive, OutlinedRectangle):
            cv2.rectangle(
                image,
                _point(primitive.rectangle.x_mm, primitive.rectangle.y_mm, pixels_per_mm),
                _point(primitive.rectangle.right_mm, primitive.rectangle.bottom_mm, pixels_per_mm),
                _to_bgr(primitive.colour),
                thickness=max(1, _to_pixels(primitive.line_width_mm, pixels_per_mm)),
            )
        elif isinstance(primitive, Segment):
            cv2.line(
                image,
                _point(primitive.start_x_mm, primitive.start_y_mm, pixels_per_mm),
                _point(primitive.end_x_mm, primitive.end_y_mm, pixels_per_mm),
                _to_bgr(primitive.colour),
                thickness=max(1, _to_pixels(primitive.line_width_mm, pixels_per_mm)),
            )
        else:
            _draw_label(
                image=image, label=primitive, pixels_per_mm=pixels_per_mm, dots_per_inch=dots_per_inch
            )

    return image


def _marker_primitives(
    square: Rectangle,
    cells: np.ndarray,
    marker_colour: tuple[int, int, int],
    background_colour: tuple[int, int, int],
) -> list[Primitive]:
    """
    The marker as a black square with the white cells painted back on top.

    Runs of adjacent white cells in a row are merged into a single rectangle. Fewer, larger
    rectangles means fewer shared edges, and shared edges are where renderers leave hairline
    seams. It also keeps a 4x4 marker down to a handful of rectangles.
    """
    rows, columns = cells.shape
    cell_width_mm = square.width_mm / columns
    cell_height_mm = square.height_mm / rows

    primitives: list[Primitive] = [FilledRectangle(rectangle=square, colour=marker_colour)]
    for row in range(rows):
        for start, end in _white_runs(cells[row]):
            primitives.append(
                FilledRectangle(
                    rectangle=Rectangle(
                        x_mm=square.x_mm + start * cell_width_mm,
                        y_mm=square.y_mm + row * cell_height_mm,
                        width_mm=(end - start) * cell_width_mm,
                        height_mm=cell_height_mm,
                    ),
                    colour=background_colour,
                )
            )

    return primitives


def _white_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Half-open column ranges of consecutive white (not black) cells in one marker row."""
    runs = []
    start = None
    for column, is_black in enumerate([*row.tolist(), True]):
        if is_black and start is not None:
            runs.append((start, column))
            start = None
        elif not is_black and start is None:
            start = column

    return runs


def _legend(layout: MatLayout, style: MatStyle) -> list[Primitive]:
    """
    The calibration bar and the mat's own labelling, down the free left-hand strip.

    The calibration bar is the check on the one assumption everything else rests on: that the
    sheet came out of the printer at 100% scale. "Fit to page" quietly shrinks A3 by a few
    percent, which would put a constant scale error into every millimetre the detector
    reports, with nothing to reveal it. Measuring the bar takes five seconds.
    """
    area = layout.legend_area
    lines = _legend_lines(layout=layout, style=style)
    block_height_mm = style.calibration_length_mm + _LABEL_GAP_MM + len(lines) * _LABEL_LINE_HEIGHT_MM
    required_width_mm = _LEGEND_PADDING_MM + _CALIBRATION_TICK_MM

    if area.height_mm < block_height_mm or area.width_mm < required_width_mm:
        raise ValueError(
            f'The legend needs at least {required_width_mm:.0f} x {block_height_mm:.0f} mm of '
            f'free strip down the left edge of the mat, but only '
            f'{area.width_mm:.1f} x {area.height_mm:.1f} mm is available. Reduce '
            f'calibration_length_mm, widen the strip by narrowing the card grid, or set '
            f'draw_legend = false.'
        )

    left_mm = area.x_mm + _LEGEND_PADDING_MM
    top_mm = area.y_mm + (area.height_mm - block_height_mm) / 2
    bottom_mm = top_mm + style.calibration_length_mm
    centre_x_mm = left_mm + _CALIBRATION_TICK_MM / 2

    primitives: list[Primitive] = [
        Segment(
            start_x_mm=centre_x_mm,
            start_y_mm=top_mm,
            end_x_mm=centre_x_mm,
            end_y_mm=bottom_mm,
            colour=style.legend_colour,
            line_width_mm=_CALIBRATION_LINE_WIDTH_MM,
        )
    ]
    for tick_y_mm in (top_mm, bottom_mm):
        primitives.append(
            Segment(
                start_x_mm=left_mm,
                start_y_mm=tick_y_mm,
                end_x_mm=left_mm + _CALIBRATION_TICK_MM,
                end_y_mm=tick_y_mm,
                colour=style.legend_colour,
                line_width_mm=_CALIBRATION_LINE_WIDTH_MM,
            )
        )

    for index, text in enumerate(lines):
        primitives.append(
            Label(
                x_mm=left_mm,
                baseline_y_mm=bottom_mm + _LABEL_GAP_MM + (index + 1) * _LABEL_LINE_HEIGHT_MM,
                text=text,
                colour=style.legend_colour,
                size_pt=style.legend_text_size_pt,
                max_width_mm=area.right_mm - left_mm - _LEGEND_PADDING_MM,
            )
        )

    return primitives


def _legend_lines(layout: MatLayout, style: MatStyle) -> list[str]:
    """Short enough to fit the strip: roughly twelve characters at the default text size."""
    return [
        f'{style.calibration_length_mm:g} mm exactly',
        'print at 100%',
        layout.dictionary_name,
        'ids ' + ' '.join(str(marker.id) for marker in layout.markers),
        f'marker {layout.marker_size_mm:g} mm',
    ]


def _fill_pixels(
    image: np.ndarray,
    rectangle: Rectangle,
    colour: tuple[int, int, int],
    pixels_per_mm: float,
) -> None:
    """
    Fill by slicing rather than by ``cv2.rectangle``, so edges land on exact pixel boundaries.

    Half-open rounded bounds mean two rectangles that share an edge in millimetres also share
    it in pixels, with no gap and no double-covered row. That matters for the marker cells,
    where a one-pixel seam is a one-pixel error in the pattern.
    """
    left = _to_pixels(rectangle.x_mm, pixels_per_mm)
    top = _to_pixels(rectangle.y_mm, pixels_per_mm)
    right = _to_pixels(rectangle.right_mm, pixels_per_mm)
    bottom = _to_pixels(rectangle.bottom_mm, pixels_per_mm)
    image[top:bottom, left:right] = _to_bgr(colour)


def _draw_label(
    image: np.ndarray,
    label: Label,
    pixels_per_mm: float,
    dots_per_inch: float,
) -> None:
    height_px = label.size_pt * dots_per_inch / 72.0
    thickness = max(1, round(height_px / 12))
    scale = height_px / _HERSHEY_CAP_HEIGHT_PX

    (text_width_px, _), _ = cv2.getTextSize(label.text, _RASTER_FONT, scale, thickness)
    limit_px = label.max_width_mm * pixels_per_mm
    if text_width_px > limit_px > 0:
        scale *= limit_px / text_width_px

    cv2.putText(
        image,
        label.text,
        _point(label.x_mm, label.baseline_y_mm, pixels_per_mm),
        _RASTER_FONT,
        fontScale=scale,
        color=_to_bgr(label.colour),
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )


def _point(x_mm: float, y_mm: float, pixels_per_mm: float) -> tuple[int, int]:
    return _to_pixels(x_mm, pixels_per_mm), _to_pixels(y_mm, pixels_per_mm)


def _to_pixels(millimetres: float, pixels_per_mm: float) -> int:
    return round(millimetres * pixels_per_mm)


def _to_bgr(colour: Sequence[int]) -> tuple[int, int, int]:
    red, green, blue = colour

    return int(blue), int(green), int(red)
