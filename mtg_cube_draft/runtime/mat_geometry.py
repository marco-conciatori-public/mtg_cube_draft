"""
The printed mat as the recogniser sees it: the geometry artifact, loaded.

``configs/mat_geometry.toml`` is generated from the same layout that draws the mat
(``offline/generate_mat.py``), so nothing here is a measurement or a guess. This module only reads
it and hands the numbers over in the shapes OpenCV wants: marker corners as float arrays, in the
corner order ``cv2.aruco`` returns, and rectangles as ``(x, y, width, height)`` in millimetres.

Python 3.8 syntax: this runs on the robot. See CLAUDE.md.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy

from mtg_cube_draft import config, paths

Rectangle = Tuple[float, float, float, float]

_GEOMETRY_FILE = 'mat_geometry.toml'


class MatGeometry:
    """Marker positions, the dark field and the white marker patches, in mat millimetres."""

    def __init__(
        self,
        width_mm: float,
        height_mm: float,
        dictionary_name: str,
        marker_corners_mm: Dict[int, numpy.ndarray],
        field_mm: Rectangle,
        quiet_zones_mm: Dict[int, Rectangle],
        card_slots_mm: Optional[List[Rectangle]] = None,
    ) -> None:
        if not marker_corners_mm:
            raise ValueError('A mat needs at least one marker.')
        if set(quiet_zones_mm) != set(marker_corners_mm):
            raise ValueError(
                f'Every marker needs a quiet zone and every quiet zone a marker: markers '
                f'{sorted(marker_corners_mm)}, quiet zones {sorted(quiet_zones_mm)}.'
            )

        self.width_mm = float(width_mm)
        self.height_mm = float(height_mm)
        self.dictionary_name = str(dictionary_name)
        self.marker_corners_mm = {
            int(marker_id): numpy.asarray(corners, dtype=numpy.float32).reshape(4, 2)
            for marker_id, corners in marker_corners_mm.items()
        }
        self.field_mm = _rectangle(field_mm)
        self.quiet_zones_mm = {int(marker_id): _rectangle(zone) for marker_id, zone in quiet_zones_mm.items()}
        self.card_slots_mm = [_rectangle(slot) for slot in (card_slots_mm or [])]

    @property
    def marker_ids(self) -> List[int]:
        return sorted(self.marker_corners_mm)

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> 'MatGeometry':
        """Read the artifact, by default the committed ``configs/mat_geometry.toml``."""
        resolved = Path(path) if path is not None else paths.config_folder() / _GEOMETRY_FILE
        if not resolved.is_absolute():
            resolved = paths.from_root(str(resolved))

        return cls.from_dict(data=config.read_toml(resolved), source=str(resolved))

    @classmethod
    def from_dict(cls, data: Dict[str, Any], source: str = 'the mat geometry') -> 'MatGeometry':
        missing = [
            key
            for key in ('mat_width_mm', 'mat_height_mm', 'aruco_dictionary', 'field_mm', 'marker')
            if key not in data
        ]
        markers = data.get('marker', [])
        if any('quiet_zone_mm' not in marker for marker in markers):
            missing.append('marker.quiet_zone_mm')
        if missing:
            raise ValueError(
                f'{source} is missing {missing}. It predates the card finder; regenerate it with '
                'offline/generate_mat.py (the printed mat does not change).'
            )

        return cls(
            width_mm=data['mat_width_mm'],
            height_mm=data['mat_height_mm'],
            dictionary_name=data['aruco_dictionary'],
            marker_corners_mm={marker['id']: marker['corners_mm'] for marker in markers},
            field_mm=data['field_mm'],
            quiet_zones_mm={marker['id']: marker['quiet_zone_mm'] for marker in markers},
            card_slots_mm=data.get('card_slots_mm', []),
        )


def _rectangle(values: Any) -> Rectangle:
    numbers = [float(value) for value in values]
    if len(numbers) != 4 or numbers[2] <= 0 or numbers[3] <= 0:
        raise ValueError(f'A rectangle is [x, y, width, height] with a positive size, got {values}.')

    return numbers[0], numbers[1], numbers[2], numbers[3]
