"""
A minimal vector PDF writer: filled rectangles, stroked rectangles, lines and text.

**Why a PDF at all, and why hand-rolled.** The mat is only useful if it prints at exactly
100% scale, because every millimetre the detector reports is derived from the printed marker
size. A PNG carries no physical size a print dialog will respect, and "fit to page" is the
default almost everywhere. A PDF states its page size in points and both home printers and
print shops honour it.

The mat is pure vector work (rectangles, a few lines, a few labels), so the PDF needed here
is a very small subset of the format and comes to about a hundred lines. That is cheaper
than taking on reportlab, and it keeps the exact geometry under our own control. The output
uses only base-14 Helvetica, so no font is embedded and no viewer has to substitute one.

This module speaks the same coordinates as the rest of the mat code: millimetres, origin at
the top-left, y down. PDF's own bottom-left origin and points are converted internally.
"""

from collections.abc import Sequence
from pathlib import Path

_POINTS_PER_MM = 72.0 / 25.4
_PDF_ENCODING = 'latin-1'

# Object numbers are fixed because the document structure is fixed.
_CATALOG, _PAGES, _PAGE, _CONTENTS, _FONT = 1, 2, 3, 4, 5
_OBJECT_COUNT = 5


def to_points(millimetres: float) -> float:
    """Convert millimetres to PDF points (1 point = 1/72 inch)."""
    return millimetres * _POINTS_PER_MM


class PdfCanvas:
    """
    A single-page PDF built up as a list of drawing operations.

    Drawing calls append to a content stream in order, so later calls paint over earlier ones.
    Colours are RGB triples of 0 to 255 integers, matching how they are written in the TOML
    config and how OpenCV thinks about them.
    """

    def __init__(self, width_mm: float, height_mm: float) -> None:
        self.width_mm = width_mm
        self.height_mm = height_mm
        self._operations: list[str] = []

    def fill_rectangle(
        self,
        x_mm: float,
        y_mm: float,
        width_mm: float,
        height_mm: float,
        colour: Sequence[int],
    ) -> None:
        """Fill a rectangle anchored at its top-left corner."""
        self._operations.append(_colour_operator(colour, stroking=False))
        self._operations.append(f'{self._rectangle(x_mm, y_mm, width_mm, height_mm)} f')

    def stroke_rectangle(
        self,
        x_mm: float,
        y_mm: float,
        width_mm: float,
        height_mm: float,
        colour: Sequence[int],
        line_width_mm: float,
    ) -> None:
        """Outline a rectangle. The stroke is centred on the edge, as PDF always does it."""
        self._operations.append(_colour_operator(colour, stroking=True))
        self._operations.append(f'{to_points(line_width_mm):.4f} w')
        self._operations.append(f'{self._rectangle(x_mm, y_mm, width_mm, height_mm)} S')

    def line(
        self,
        start_x_mm: float,
        start_y_mm: float,
        end_x_mm: float,
        end_y_mm: float,
        colour: Sequence[int],
        line_width_mm: float,
    ) -> None:
        self._operations.append(_colour_operator(colour, stroking=True))
        self._operations.append(f'{to_points(line_width_mm):.4f} w')
        self._operations.append(
            f'{to_points(start_x_mm):.4f} {self._y(start_y_mm):.4f} m '
            f'{to_points(end_x_mm):.4f} {self._y(end_y_mm):.4f} l S'
        )

    def text(
        self,
        x_mm: float,
        y_mm: float,
        text: str,
        colour: Sequence[int],
        size_pt: float,
    ) -> None:
        """Draw left-aligned Helvetica. ``y_mm`` is the text baseline, not its top."""
        self._operations.append(_colour_operator(colour, stroking=False))
        self._operations.append(
            f'BT /F1 {size_pt:.2f} Tf {to_points(x_mm):.4f} {self._y(y_mm):.4f} Td '
            f'({_escape_text(text)}) Tj ET'
        )

    def to_bytes(self) -> bytes:
        """Render the whole document. Deterministic: the same drawing gives the same bytes."""
        content = '\n'.join(self._operations).encode(_PDF_ENCODING)
        bodies = {
            _CATALOG: b'<< /Type /Catalog /Pages 2 0 R >>',
            _PAGES: b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            _PAGE: (
                f'<< /Type /Page /Parent 2 0 R /MediaBox '
                f'[0 0 {to_points(self.width_mm):.4f} {to_points(self.height_mm):.4f}] '
                f'/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>'
            ).encode(_PDF_ENCODING),
            _CONTENTS: (
                f'<< /Length {len(content)} >>\nstream\n'.encode(_PDF_ENCODING) + content + b'\nendstream'
            ),
            _FONT: (b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>'),
        }

        # The second line's high bytes are the conventional marker telling tools, and anything
        # that transfers the file, that this is binary and must not be newline-translated.
        document = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
        offsets = []
        for number in range(1, _OBJECT_COUNT + 1):
            offsets.append(len(document))
            document += f'{number} 0 obj\n'.encode(_PDF_ENCODING) + bodies[number] + b'\nendobj\n'

        xref_offset = len(document)
        document += f'xref\n0 {_OBJECT_COUNT + 1}\n'.encode(_PDF_ENCODING)
        # Every xref entry is exactly 20 bytes, including the trailing space and newline.
        document += b'0000000000 65535 f \n'
        for offset in offsets:
            document += f'{offset:010d} 00000 n \n'.encode(_PDF_ENCODING)

        document += (
            f'trailer\n<< /Size {_OBJECT_COUNT + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n'
        ).encode(_PDF_ENCODING)

        return bytes(document)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())

    def _rectangle(self, x_mm: float, y_mm: float, width_mm: float, height_mm: float) -> str:
        # PDF's "re" operator takes the lower-left corner, which is the far edge once y is down.
        return (
            f'{to_points(x_mm):.4f} {self._y(y_mm + height_mm):.4f} '
            f'{to_points(width_mm):.4f} {to_points(height_mm):.4f} re'
        )

    def _y(self, y_mm: float) -> float:
        return to_points(self.height_mm - y_mm)


def _colour_operator(colour: Sequence[int], stroking: bool) -> str:
    if len(colour) != 3:
        raise ValueError(f'A colour needs three 0-255 components, got {list(colour)}.')
    if any(not 0 <= component <= 255 for component in colour):
        raise ValueError(f'Colour components must be between 0 and 255, got {list(colour)}.')

    components = ' '.join(f'{component / 255:.4f}' for component in colour)

    return f'{components} {"RG" if stroking else "rg"}'


def _escape_text(text: str) -> str:
    # The backslash has to go first, or it would escape the escapes added after it.
    for character, replacement in (('\\', r'\\'), ('(', r'\('), (')', r'\)')):
        text = text.replace(character, replacement)

    # Helvetica with WinAnsiEncoding cannot express anything outside latin-1. Labels here are
    # ASCII, so this only ever fires on a hand-edited config, and a "?" beats a crash.
    return text.encode(_PDF_ENCODING, errors='replace').decode(_PDF_ENCODING)
