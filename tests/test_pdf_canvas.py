"""
The PDF writer is hand-rolled, so it gets checked against a real parser rather than only
against itself. pypdf is a development-only dependency and never reaches the robot, so where
the suite runs on the Jetson, from the Jetson repo's venv, this module is skipped.
"""

import pytest

from mtg_cube_draft.offline import pdf_canvas
from mtg_cube_draft.offline.pdf_canvas import PdfCanvas

PdfReader = pytest.importorskip('pypdf').PdfReader

_BLACK = (0, 0, 0)


def read_back(canvas, tmp_path):
    path = tmp_path / 'nested' / 'canvas.pdf'
    canvas.save(path)

    return PdfReader(path)


def test_a_saved_file_parses_and_has_exactly_one_page(tmp_path):
    canvas = PdfCanvas(width_mm=420.0, height_mm=297.0)
    canvas.fill_rectangle(x_mm=1.0, y_mm=2.0, width_mm=3.0, height_mm=4.0, colour=_BLACK)

    assert len(read_back(canvas, tmp_path).pages) == 1


def test_the_page_is_the_requested_physical_size(tmp_path):
    """The entire reason for emitting a PDF: a page size a print dialog will honour."""
    reader = read_back(PdfCanvas(width_mm=420.0, height_mm=297.0), tmp_path)
    media_box = reader.pages[0].mediabox

    assert float(media_box.width) == pytest.approx(pdf_canvas.to_points(420.0))
    assert float(media_box.height) == pytest.approx(pdf_canvas.to_points(297.0))


def test_millimetres_convert_to_points():
    assert pdf_canvas.to_points(25.4) == pytest.approx(72.0)


def test_y_is_flipped_because_pdf_measures_from_the_bottom(tmp_path):
    """
    The one transform in this module that a printed mat would expose and nothing else would.

    A rectangle 10 mm from the top of a 100 mm page has its lower edge 85 mm up from the
    bottom in PDF's own coordinates.
    """
    canvas = PdfCanvas(width_mm=50.0, height_mm=100.0)
    canvas.fill_rectangle(x_mm=10.0, y_mm=10.0, width_mm=20.0, height_mm=5.0, colour=_BLACK)

    content = read_back(canvas, tmp_path).pages[0].get_contents().get_data().decode('latin-1')

    expected_y = pdf_canvas.to_points(85.0)
    assert f'{pdf_canvas.to_points(10.0):.4f} {expected_y:.4f}' in content


def test_text_survives_the_round_trip(tmp_path):
    canvas = PdfCanvas(width_mm=50.0, height_mm=50.0)
    canvas.text(x_mm=5.0, y_mm=10.0, text='100 mm', colour=_BLACK, size_pt=8.0)

    assert '100 mm' in read_back(canvas, tmp_path).pages[0].extract_text()


def test_brackets_and_backslashes_in_text_do_not_break_the_stream(tmp_path):
    """Unescaped parentheses would end the PDF string early and corrupt everything after it."""
    canvas = PdfCanvas(width_mm=50.0, height_mm=50.0)
    canvas.text(x_mm=5.0, y_mm=10.0, text=r'a (b) \c', colour=_BLACK, size_pt=8.0)

    assert 'a (b) \\c' in read_back(canvas, tmp_path).pages[0].extract_text()


def test_the_same_drawing_always_produces_the_same_bytes():
    def draw():
        canvas = PdfCanvas(width_mm=20.0, height_mm=20.0)
        canvas.stroke_rectangle(
            x_mm=1.0, y_mm=1.0, width_mm=2.0, height_mm=3.0, colour=(1, 2, 3), line_width_mm=0.5
        )
        canvas.line(
            start_x_mm=0.0,
            start_y_mm=0.0,
            end_x_mm=5.0,
            end_y_mm=5.0,
            colour=_BLACK,
            line_width_mm=0.2,
        )

        return canvas.to_bytes()

    assert draw() == draw()


@pytest.mark.parametrize('colour', [(0, 0), (0, 0, 0, 0), (-1, 0, 0), (0, 256, 0)])
def test_bad_colours_are_rejected(colour):
    canvas = PdfCanvas(width_mm=10.0, height_mm=10.0)

    with pytest.raises(ValueError, match=r'[Cc]olour'):
        canvas.fill_rectangle(x_mm=0.0, y_mm=0.0, width_mm=1.0, height_mm=1.0, colour=colour)
