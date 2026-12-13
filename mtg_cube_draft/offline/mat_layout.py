"""
Geometry of the printable draft mat.

Pure millimetre arithmetic: no OpenCV, no file I/O, no drawing. Keeping it separate means
the layout can be checked in tests without rendering anything, and it means there is exactly
one place that decides where a marker sits.

**Mat coordinates: origin at the top-left corner of the printed sheet, x to the right, y
down, in millimetres.** Y pointing down matches OpenCV's image convention, so a rectified
top-down view of the mat is a plain scaling of these numbers with no axis flip in between.

The layout is also what gets serialised to the geometry artifact (:func:`geometry_toml`),
which the detector reads. Mat and detector therefore cannot disagree about where the markers
are: both are derived from this module.
"""

from dataclasses import dataclass

# Clockwise from the top left, matching the order OpenCV returns a marker's own corners in.
MARKER_POSITIONS: tuple[str, ...] = ('top_left', 'top_right', 'bottom_right', 'bottom_left')

# Millimetre slack allowed when comparing rectangles, so that float arithmetic on values that
# are mathematically flush does not report a collision.
_TOLERANCE_MM = 1e-6


@dataclass(frozen=True)
class Rectangle:
    """An axis-aligned rectangle in mat millimetres, anchored at its top-left corner."""

    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float

    @property
    def right_mm(self) -> float:
        return self.x_mm + self.width_mm

    @property
    def bottom_mm(self) -> float:
        return self.y_mm + self.height_mm

    @property
    def centre_x_mm(self) -> float:
        return self.x_mm + self.width_mm / 2

    @property
    def centre_y_mm(self) -> float:
        return self.y_mm + self.height_mm / 2

    def corners_mm(self) -> tuple[tuple[float, float], ...]:
        """The four corners clockwise from the top left, matching OpenCV's ArUco order."""
        return (
            (self.x_mm, self.y_mm),
            (self.right_mm, self.y_mm),
            (self.right_mm, self.bottom_mm),
            (self.x_mm, self.bottom_mm),
        )

    def shrunk_by(self, amount_mm: float) -> 'Rectangle':
        """The same rectangle inset by ``amount_mm`` on all four sides."""
        return Rectangle(
            x_mm=self.x_mm + amount_mm,
            y_mm=self.y_mm + amount_mm,
            width_mm=self.width_mm - 2 * amount_mm,
            height_mm=self.height_mm - 2 * amount_mm,
        )

    def contains(self, other: 'Rectangle') -> bool:
        """True when ``other`` lies inside this rectangle. Flush edges count as inside."""
        return (
            self.x_mm <= other.x_mm + _TOLERANCE_MM
            and self.y_mm <= other.y_mm + _TOLERANCE_MM
            and other.right_mm <= self.right_mm + _TOLERANCE_MM
            and other.bottom_mm <= self.bottom_mm + _TOLERANCE_MM
        )

    def overlaps(self, other: 'Rectangle') -> bool:
        """True when the two rectangles share area. Merely touching edges do not count."""
        return (
            self.x_mm < other.right_mm - _TOLERANCE_MM
            and other.x_mm < self.right_mm - _TOLERANCE_MM
            and self.y_mm < other.bottom_mm - _TOLERANCE_MM
            and other.y_mm < self.bottom_mm - _TOLERANCE_MM
        )


@dataclass(frozen=True)
class Marker:
    """One corner marker: the black ArUco square plus the white patch it is printed on."""

    id: int
    position: str
    square: Rectangle
    quiet_zone: Rectangle


@dataclass(frozen=True)
class MatLayout:
    """Everything about the mat that is a position or a size. Colours live in the style."""

    page: Rectangle
    field: Rectangle
    markers: tuple[Marker, ...]
    card_slots: tuple[Rectangle, ...]
    card_slot_rows: int
    card_slot_columns: int
    legend_area: Rectangle
    dictionary_name: str
    marker_size_mm: float

    def card_grid(self) -> Rectangle | None:
        """Bounding box of every card slot, or None when the grid is switched off."""
        if not self.card_slots:
            return None

        left = min(slot.x_mm for slot in self.card_slots)
        top = min(slot.y_mm for slot in self.card_slots)
        right = max(slot.right_mm for slot in self.card_slots)
        bottom = max(slot.bottom_mm for slot in self.card_slots)

        return Rectangle(x_mm=left, y_mm=top, width_mm=right - left, height_mm=bottom - top)


def build_layout(
    page_width_mm: float,
    page_height_mm: float,
    page_margin_mm: float,
    aruco_dictionary: str,
    marker_ids: list[int],
    marker_size_mm: float,
    marker_quiet_zone_mm: float,
    marker_inset_mm: float,
    card_slot_columns: int,
    card_slot_rows: int,
    card_slot_width_mm: float,
    card_slot_height_mm: float,
    card_slot_column_gap_mm: float,
    card_slot_row_gap_mm: float,
) -> MatLayout:
    """
    Place the markers and the card slots on the sheet, then check that they all fit.

    Sizes are in millimetres of *printed* output. ``marker_size_mm`` is the side of the black
    ArUco square including its own black border ring, which is the length ``cv2.aruco``
    expects when it is later given object points for pose estimation.

    Raises ValueError with an actionable message if the numbers do not fit, rather than
    emitting a mat that cannot be detected.
    """
    page = Rectangle(x_mm=0.0, y_mm=0.0, width_mm=page_width_mm, height_mm=page_height_mm)
    field = page.shrunk_by(page_margin_mm)
    _check_positive(field=field, page_margin_mm=page_margin_mm)

    markers = _build_markers(
        field=field,
        marker_ids=marker_ids,
        marker_size_mm=marker_size_mm,
        marker_quiet_zone_mm=marker_quiet_zone_mm,
        marker_inset_mm=marker_inset_mm,
    )
    card_slots = _build_card_slots(
        field=field,
        columns=card_slot_columns,
        rows=card_slot_rows,
        slot_width_mm=card_slot_width_mm,
        slot_height_mm=card_slot_height_mm,
        column_gap_mm=card_slot_column_gap_mm,
        row_gap_mm=card_slot_row_gap_mm,
    )

    layout = MatLayout(
        page=page,
        field=field,
        markers=markers,
        card_slots=card_slots,
        card_slot_rows=card_slot_rows if card_slots else 0,
        card_slot_columns=card_slot_columns if card_slots else 0,
        legend_area=_build_legend_area(field=field, markers=markers, card_slots=card_slots),
        dictionary_name=aruco_dictionary,
        marker_size_mm=marker_size_mm,
    )
    _validate(layout)

    return layout


def geometry_toml(layout: MatLayout) -> str:
    """
    Serialise the layout as the geometry artifact the detector reads.

    Deterministic on purpose: no timestamps, no machine names. Regenerating from an unchanged
    config produces a byte-identical file, so the committed artifact only shows up in a diff
    when the mat has actually changed, which is exactly when it needs reprinting.
    """
    lines = [
        '# GENERATED FILE, do not edit by hand.',
        '# Produced by mtg_cube_draft/offline/generate_mat.py from configs/generate_mat.toml.',
        '#',
        '# This is the contract between the printed mat and the detector: both sides come from',
        '# the same layout, so they cannot disagree. If this file changes, the physical mat has',
        '# to be reprinted, and the reverse is just as true.',
        '#',
        '# Mat coordinates: origin at the top-left corner of the sheet, x right, y down,',
        '# millimetres. Every marker is printed upright, so the corner order below is the same',
        '# order cv2.aruco.detectMarkers returns: top-left, top-right, bottom-right, bottom-left.',
        '#',
        '# The millimetre values assume the sheet was printed at 100% scale. Check the 100 mm',
        '# calibration bar on the printed mat with a ruler before trusting them.',
        '',
        f'mat_width_mm = {_number(layout.page.width_mm)}',
        f'mat_height_mm = {_number(layout.page.height_mm)}',
        f'aruco_dictionary = "{layout.dictionary_name}"',
        f'marker_size_mm = {_number(layout.marker_size_mm)}',
        f'marker_ids = [{", ".join(str(marker.id) for marker in layout.markers)}]',
        '',
        '# [x, y, width, height] of the dark printed field, inside the white page margin. The',
        '# card finder works only inside it: the paper margin and the table beyond are not mat.',
        f'field_mm = {_rectangle(layout.field)}',
        '',
        f'card_slot_rows = {layout.card_slot_rows}',
        f'card_slot_columns = {layout.card_slot_columns}',
        '# [x, y, width, height] per slot, row-major from the top left. Advisory placement',
        '# guides only: recognition looks for the cards themselves, not at these rectangles.',
        f'card_slots_mm = {_rectangle_list(layout.card_slots)}',
        '',
    ]

    for marker in layout.markers:
        corners = ', '.join(f'[{_number(x)}, {_number(y)}]' for x, y in marker.square.corners_mm())
        lines += [
            '[[marker]]',
            f'id = {marker.id}',
            f'position = "{marker.position}"',
            f'corners_mm = [{corners}]',
            '# [x, y, width, height] of the white patch around the marker, which is not a card.',
            f'quiet_zone_mm = {_rectangle(marker.quiet_zone)}',
            '',
        ]

    return '\n'.join(lines)


def _build_markers(
    field: Rectangle,
    marker_ids: list[int],
    marker_size_mm: float,
    marker_quiet_zone_mm: float,
    marker_inset_mm: float,
) -> tuple[Marker, ...]:
    if len(marker_ids) != len(MARKER_POSITIONS):
        raise ValueError(
            f'marker_ids needs exactly {len(MARKER_POSITIONS)} entries, one per corner in the '
            f'order {MARKER_POSITIONS}, got {marker_ids}.'
        )
    if len(set(marker_ids)) != len(marker_ids):
        raise ValueError(f'marker_ids must all differ, got {marker_ids}.')
    if any(marker_id < 0 for marker_id in marker_ids):
        raise ValueError(f'marker_ids must be non-negative, got {marker_ids}.')
    if marker_size_mm <= 0:
        raise ValueError(f'marker_size_mm must be positive, got {marker_size_mm}.')
    if marker_quiet_zone_mm <= 0:
        # The marker's outermost ring is black, so on a dark field it has nothing to contrast
        # against and detection fails. The white patch is what makes the marker findable.
        raise ValueError(
            f'marker_quiet_zone_mm must be positive, got {marker_quiet_zone_mm}. The ArUco '
            f'square is black on its outer edge, so without a white patch under it the marker '
            f'blends into the dark field and cannot be detected.'
        )

    patch_size_mm = marker_size_mm + 2 * marker_quiet_zone_mm
    left_mm = field.x_mm + marker_inset_mm
    right_mm = field.right_mm - marker_inset_mm - patch_size_mm
    top_mm = field.y_mm + marker_inset_mm
    bottom_mm = field.bottom_mm - marker_inset_mm - patch_size_mm
    origins = {
        'top_left': (left_mm, top_mm),
        'top_right': (right_mm, top_mm),
        'bottom_right': (right_mm, bottom_mm),
        'bottom_left': (left_mm, bottom_mm),
    }

    markers = []
    for marker_id, position in zip(marker_ids, MARKER_POSITIONS, strict=True):
        x_mm, y_mm = origins[position]
        quiet_zone = Rectangle(x_mm=x_mm, y_mm=y_mm, width_mm=patch_size_mm, height_mm=patch_size_mm)
        markers.append(
            Marker(
                id=marker_id,
                position=position,
                square=quiet_zone.shrunk_by(marker_quiet_zone_mm),
                quiet_zone=quiet_zone,
            )
        )

    return tuple(markers)


def _build_card_slots(
    field: Rectangle,
    columns: int,
    rows: int,
    slot_width_mm: float,
    slot_height_mm: float,
    column_gap_mm: float,
    row_gap_mm: float,
) -> tuple[Rectangle, ...]:
    if columns <= 0 or rows <= 0:
        return ()
    if slot_width_mm <= 0 or slot_height_mm <= 0:
        raise ValueError(f'card slot size must be positive, got {slot_width_mm} x {slot_height_mm} mm.')

    grid_width_mm = columns * slot_width_mm + (columns - 1) * column_gap_mm
    grid_height_mm = rows * slot_height_mm + (rows - 1) * row_gap_mm
    origin_x_mm = field.centre_x_mm - grid_width_mm / 2
    origin_y_mm = field.centre_y_mm - grid_height_mm / 2

    return tuple(
        Rectangle(
            x_mm=origin_x_mm + column * (slot_width_mm + column_gap_mm),
            y_mm=origin_y_mm + row * (slot_height_mm + row_gap_mm),
            width_mm=slot_width_mm,
            height_mm=slot_height_mm,
        )
        for row in range(rows)
        for column in range(columns)
    )


def _build_legend_area(
    field: Rectangle,
    markers: tuple[Marker, ...],
    card_slots: tuple[Rectangle, ...],
) -> Rectangle:
    """
    The strip down the left edge, between the two left-hand markers and left of the cards.

    This is the only part of the field that no card can legitimately land on, which makes it
    the one place the calibration bar and the mat's own labelling can go.
    """
    by_position = {marker.position: marker for marker in markers}
    top_mm = by_position['top_left'].quiet_zone.bottom_mm
    bottom_mm = by_position['bottom_left'].quiet_zone.y_mm
    right_mm = min([slot.x_mm for slot in card_slots], default=field.right_mm)

    return Rectangle(
        x_mm=field.x_mm,
        y_mm=top_mm,
        width_mm=max(0.0, right_mm - field.x_mm),
        height_mm=max(0.0, bottom_mm - top_mm),
    )


def _validate(layout: MatLayout) -> None:
    for marker in layout.markers:
        if not layout.field.contains(marker.quiet_zone):
            raise ValueError(
                f'The {marker.position} marker patch {_describe(marker.quiet_zone)} does not fit '
                f'inside the mat field {_describe(layout.field)}. Reduce marker_size_mm, '
                f'marker_quiet_zone_mm or marker_inset_mm.'
            )

    for first, second in _pairs(layout.markers):
        if first.quiet_zone.overlaps(second.quiet_zone):
            raise ValueError(
                f'The {first.position} and {second.position} marker patches overlap. The sheet '
                f'is too small for markers this size: reduce marker_size_mm or '
                f'marker_quiet_zone_mm.'
            )

    grid = layout.card_grid()
    if grid is None:
        return

    if not layout.field.contains(grid):
        raise ValueError(
            f'The card grid {_describe(grid)} does not fit inside the mat field '
            f'{_describe(layout.field)}. Reduce the slot gaps, the slot size, or the number of '
            f'rows and columns.'
        )

    for marker in layout.markers:
        for index, slot in enumerate(layout.card_slots):
            if slot.overlaps(marker.quiet_zone):
                raise ValueError(
                    f'Card slot {index} {_describe(slot)} overlaps the {marker.position} marker '
                    f'patch {_describe(marker.quiet_zone)}. A card laid there would hide the '
                    f'marker and the mat could not be located. Reduce card_slot_column_gap_mm '
                    f'or marker_size_mm.'
                )


def _check_positive(field: Rectangle, page_margin_mm: float) -> None:
    if field.width_mm <= 0 or field.height_mm <= 0:
        raise ValueError(
            f'page_margin_mm = {page_margin_mm} leaves no mat field on a '
            f'{_number(field.width_mm + 2 * page_margin_mm)} x '
            f'{_number(field.height_mm + 2 * page_margin_mm)} mm sheet.'
        )


def _pairs(markers: tuple[Marker, ...]) -> list[tuple[Marker, Marker]]:
    return [
        (markers[first], markers[second])
        for first in range(len(markers))
        for second in range(first + 1, len(markers))
    ]


def _describe(rectangle: Rectangle) -> str:
    return (
        f'({_number(rectangle.x_mm)}, {_number(rectangle.y_mm)}) '
        f'{_number(rectangle.width_mm)} x {_number(rectangle.height_mm)} mm'
    )


def _rectangle_list(rectangles: tuple[Rectangle, ...]) -> str:
    if not rectangles:
        return '[]'

    entries = ',\n    '.join(_rectangle(rectangle) for rectangle in rectangles)

    return f'[\n    {entries},\n]'


def _rectangle(rectangle: Rectangle) -> str:
    return (
        f'[{_number(rectangle.x_mm)}, {_number(rectangle.y_mm)}, '
        f'{_number(rectangle.width_mm)}, {_number(rectangle.height_mm)}]'
    )


def _number(value: float) -> str:
    """Format a millimetre value as TOML, always keeping a decimal point so the type is float."""
    text = f'{value:.4f}'.rstrip('0')

    return f'{text}0' if text.endswith('.') else text
