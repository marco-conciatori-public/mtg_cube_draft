"""
The hash database artifact: what 0.6 writes and the robot reads.

One row per card image, holding the packed hash and the identity of the card it came from.
The lookup itself is 0.8; this module is only the container and its file format.

Stored as a compressed ``.npz`` rather than JSON. The hashes want to be a ``(rows, 32)``
``uint8`` matrix anyway, because that is the shape the Hamming search runs on, and this way
the robot loads one straight off disk instead of parsing a few thousand hex strings on a slow
ARM core. It is also small: 2083 rows of 256 bits is 67 kB of hash.

**The normalization parameters are stored with the hashes**, and that is the point of having
a container at all. A database built with a 4% inset and a robot cropping 6% would produce
hashes that never match, with nothing anywhere to say why. Recording them lets 0.8 check
instead of assume, with :meth:`normalization_matches`.

Python 3.8 syntax: this runs on the robot. See CLAUDE.md.
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Union

import numpy

# Keys inside the npz. Named here rather than spelled out at both ends, since a typo in one
# of them would only show up when the robot tried to load a database it could not read.
_HASHES = 'hashes'
_NAMES = 'names'
_ORACLE_IDS = 'oracle_ids'
_SCRYFALL_IDS = 'scryfall_ids'
_FACES = 'faces'
_HASH_SIZE = 'hash_size'
_INSET_FRACTION = 'inset_fraction'


class HashDatabase:
    """Packed hashes plus the card each one belongs to, and how they were made."""

    def __init__(
        self,
        hashes: numpy.ndarray,
        names: numpy.ndarray,
        oracle_ids: numpy.ndarray,
        scryfall_ids: numpy.ndarray,
        faces: numpy.ndarray,
        hash_size: int,
        inset_fraction: float,
    ) -> None:
        row_counts = {
            len(hashes),
            len(names),
            len(oracle_ids),
            len(scryfall_ids),
            len(faces),
        }
        if len(row_counts) != 1:
            raise ValueError(f'Every column must have the same number of rows, got {row_counts}.')

        self.hashes = numpy.ascontiguousarray(hashes, dtype=numpy.uint8)
        self.names = numpy.asarray(names)
        self.oracle_ids = numpy.asarray(oracle_ids)
        self.scryfall_ids = numpy.asarray(scryfall_ids)
        self.faces = numpy.asarray(faces)
        self.hash_size = int(hash_size)
        self.inset_fraction = float(inset_fraction)

    def __len__(self) -> int:
        return len(self.hashes)

    def normalization_matches(
        self,
        hash_size: int,
        inset_fraction: float,
        tolerance: float = 1e-9,
    ) -> bool:
        """
        True when a caller normalizes cards the same way this database was built.

        0.8 should refuse to match against a database this returns False for. Silently
        comparing hashes made two different ways is the failure with no symptom other than
        everything being rejected.
        """
        same_hash_size = int(hash_size) == self.hash_size

        return same_hash_size and abs(float(inset_fraction) - self.inset_fraction) <= tolerance

    def row(self, index: int) -> Dict[str, str]:
        """One row as a plain dict, for reporting and for the 0.9 annotated output."""
        return {
            'name': str(self.names[index]),
            'oracle_id': str(self.oracle_ids[index]),
            'scryfall_id': str(self.scryfall_ids[index]),
            'face': str(self.faces[index]),
        }

    def save(self, path: Union[str, Path]) -> None:
        """Write the artifact. Opened as a file so numpy cannot rename it to end in .npz."""
        with open(str(path), 'wb') as database_file:
            numpy.savez_compressed(
                database_file,
                **{
                    _HASHES: self.hashes,
                    _NAMES: self.names,
                    _ORACLE_IDS: self.oracle_ids,
                    _SCRYFALL_IDS: self.scryfall_ids,
                    _FACES: self.faces,
                    _HASH_SIZE: numpy.int32(self.hash_size),
                    _INSET_FRACTION: numpy.float64(self.inset_fraction),
                },
            )

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'HashDatabase':
        """
        Read an artifact written by :meth:`save`.

        ``allow_pickle`` stays False: nothing here needs it, and a database file is exactly
        the kind of thing that gets copied onto a robot from somewhere else.
        """
        with numpy.load(str(path), allow_pickle=False) as payload:
            missing = [key for key in (_HASHES, _HASH_SIZE, _INSET_FRACTION) if key not in payload]
            if missing:
                raise ValueError(
                    f'The hash database at "{path}" is missing {missing}. Rebuild it with '
                    'offline/build_hash_database.py.'
                )

            return cls(
                hashes=payload[_HASHES],
                names=payload[_NAMES],
                oracle_ids=payload[_ORACLE_IDS],
                scryfall_ids=payload[_SCRYFALL_IDS],
                faces=payload[_FACES],
                hash_size=int(payload[_HASH_SIZE]),
                inset_fraction=float(payload[_INSET_FRACTION]),
            )


def from_rows(
    rows: Iterable[Tuple[numpy.ndarray, Dict[str, Any]]],
    hash_size: int,
    inset_fraction: float,
) -> HashDatabase:
    """
    Build a database from an iterable of ``(packed_hash, card)`` pairs.

    ``card`` is a dict carrying at least a name; the identity fields it lacks become empty
    strings rather than failing, since a row with an unknown face is still a usable row.
    """
    materialized = list(rows)
    if not materialized:
        raise ValueError('A hash database needs at least one row.')

    return HashDatabase(
        hashes=numpy.array([packed for packed, _ in materialized], dtype=numpy.uint8),
        names=_text_column(rows=materialized, key='name'),
        oracle_ids=_text_column(rows=materialized, key='oracle_id'),
        scryfall_ids=_text_column(rows=materialized, key='scryfall_id'),
        faces=_text_column(rows=materialized, key='face'),
        hash_size=hash_size,
        inset_fraction=inset_fraction,
    )


def _text_column(rows: Iterable[Tuple[numpy.ndarray, Dict[str, Any]]], key: str) -> numpy.ndarray:
    return numpy.array([str(card.get(key) or '') for _, card in rows])


def duplicate_hash_conflicts(database: HashDatabase) -> List[List[str]]:
    """
    Rows whose hash is identical but whose card is not.

    Two arts of the same card colliding is fine and expected. Two **different** cards colliding
    means the database cannot tell them apart at any threshold, so it is the one collision
    worth reporting before a draft rather than discovering mid-pick.
    """
    by_hash = {}
    for index in range(len(database)):
        by_hash.setdefault(database.hashes[index].tobytes(), []).append(index)

    conflicts = []
    for indices in by_hash.values():
        oracle_ids = {str(database.oracle_ids[index]) for index in indices}
        if len(oracle_ids) > 1:
            conflicts.append(sorted({str(database.names[index]) for index in indices}))

    return conflicts
