"""
Generate the printable ArUco draft mat and the geometry artifact that goes with it.

Run it from the IDE with no arguments. Everything comes from ``configs/generate_mat.toml``;
there is deliberately no command line interface, since nothing here is worth typing twice.

Three outputs:

- **the PDF**, which is the thing to print. Print it at 100% scale, not "fit to page", and
  then check the 100 mm calibration bar on the left edge with a ruler. Every millimetre the
  detector later reports is derived from the printed marker size, so a silently rescaled
  print puts a constant error into the whole system.
- **the PNG**, a preview at a chosen DPI. Also usable as a synthetic input for detector work
  before the mat has been printed.
- **the geometry artifact** (``configs/mat_geometry.toml``), which is committed and read by
  the detector. It is generated from the same layout that draws the mat, so the two cannot
  disagree about where the markers are.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

from pathlib import Path
from typing import Any

import cv2

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import mat_layout, mat_render

_SUMMARY_PRINT_LEVEL = 1


def main(**overrides: Any) -> dict[str, Path]:
    """Load the config, build the mat, write every output. Returns the paths written."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return generate(parameters)


def generate(parameters: dict[str, Any]) -> dict[str, Path]:
    """Build the mat from an already loaded config and write every output."""
    layout = layout_from_config(parameters)
    style = style_from_config(parameters)

    written = {'pdf': _write_pdf(layout=layout, style=style, parameters=parameters)}
    if parameters['write_png']:
        written['png'] = _write_png(layout=layout, style=style, parameters=parameters)
    written['geometry'] = _write_geometry(layout=layout, parameters=parameters)

    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        _print_summary(layout=layout, written=written)

    return written


def layout_from_config(parameters: dict[str, Any]) -> mat_layout.MatLayout:
    """Every position and size on the mat, straight from the config keys that set them."""
    return mat_layout.build_layout(
        page_width_mm=parameters['page_width_mm'],
        page_height_mm=parameters['page_height_mm'],
        page_margin_mm=parameters['page_margin_mm'],
        aruco_dictionary=parameters['aruco_dictionary'],
        marker_ids=parameters['marker_ids'],
        marker_size_mm=parameters['marker_size_mm'],
        marker_quiet_zone_mm=parameters['marker_quiet_zone_mm'],
        marker_inset_mm=parameters['marker_inset_mm'],
        card_slot_columns=parameters['card_slot_columns'],
        card_slot_rows=parameters['card_slot_rows'],
        card_slot_width_mm=parameters['card_slot_width_mm'],
        card_slot_height_mm=parameters['card_slot_height_mm'],
        card_slot_column_gap_mm=parameters['card_slot_column_gap_mm'],
        card_slot_row_gap_mm=parameters['card_slot_row_gap_mm'],
    )


def style_from_config(parameters: dict[str, Any]) -> mat_render.MatStyle:
    """Every colour, line weight and switch on the mat."""
    return mat_render.MatStyle(
        paper_colour=tuple(parameters['paper_colour']),
        field_colour=tuple(parameters['field_colour']),
        quiet_zone_colour=tuple(parameters['quiet_zone_colour']),
        marker_colour=tuple(parameters['marker_colour']),
        card_slot_colour=tuple(parameters['card_slot_colour']),
        legend_colour=tuple(parameters['legend_colour']),
        card_slot_line_width_mm=parameters['card_slot_line_width_mm'],
        draw_card_slots=parameters['draw_card_slots'],
        draw_legend=parameters['draw_legend'],
        calibration_length_mm=parameters['calibration_length_mm'],
        legend_text_size_pt=parameters['legend_text_size_pt'],
    )


def _write_pdf(
    layout: mat_layout.MatLayout,
    style: mat_render.MatStyle,
    parameters: dict[str, Any],
) -> Path:
    path = _resolve(parameters['pdf_output'])
    mat_render.render_pdf(layout=layout, style=style).save(path)

    return path


def _write_png(
    layout: mat_layout.MatLayout,
    style: mat_render.MatStyle,
    parameters: dict[str, Any],
) -> Path:
    path = _resolve(parameters['png_output'])
    path.parent.mkdir(parents=True, exist_ok=True)
    image = mat_render.render_image(
        layout=layout,
        style=style,
        dots_per_inch=parameters['png_dots_per_inch'],
    )
    # cv2.imwrite is silent on failure, and a mat that was never written but reported as
    # written is exactly the kind of thing that gets discovered at the printer.
    if not cv2.imwrite(str(path), image):
        raise OSError(f'OpenCV could not write the preview image to "{path}".')

    return path


def _write_geometry(layout: mat_layout.MatLayout, parameters: dict[str, Any]) -> Path:
    path = _resolve(parameters['geometry_output'])
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline='\n' keeps the file byte-identical across platforms, so regenerating it on
    # Windows does not show up as a whole-file diff.
    with open(path, 'w', encoding='utf-8', newline='\n') as geometry_file:
        geometry_file.write(mat_layout.geometry_toml(layout))

    return path


def _print_summary(layout: mat_layout.MatLayout, written: dict[str, Path]) -> None:
    grid = layout.card_grid()
    print(
        f'Mat: {layout.page.width_mm:g} x {layout.page.height_mm:g} mm, '
        f'{layout.dictionary_name}, {layout.marker_size_mm:g} mm markers with ids '
        f'{[marker.id for marker in layout.markers]}.'
    )
    if grid is not None:
        print(
            f'Card slots: {layout.card_slot_columns} x {layout.card_slot_rows}, grid '
            f'{grid.width_mm:g} x {grid.height_mm:g} mm.'
        )
    for name, path in written.items():
        print(f'  {name}: "{path}"')

    print('Print the PDF at 100% scale, then measure the calibration bar before trusting the mm.')


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
