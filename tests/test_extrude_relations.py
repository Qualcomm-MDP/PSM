"""Buildings mapped as relations (multipolygons), outlines that can't be extruded, and the
texture confidence."""

import numpy as np
import pytest

from common.per_patch_confidence import (
    OPAQUE,
    SEE_THROUGH,
    clip_confidence_score,
    confidence_score,
    resolution_adequacy,
)
from mesh_builder.extrude import extrude_buildings
from tests.test_terrain import BBOX


def _ring(lon0, lat0, dlon=0.0002, dlat=0.0001):
    ring = [
        (lon0, lat0),
        (lon0 + dlon, lat0),
        (lon0 + dlon, lat0 + dlat),
        (lon0, lat0 + dlat),
        (lon0, lat0),
    ]
    return [{"lat": lat, "lon": lon} for lon, lat in ring]


OUTER = _ring(-83.7472, 42.2838)
COURTYARD = _ring(-83.74715, 42.28382, 0.00005, 0.00003)


def _relation(members, tags=None, rid=7):
    return {
        "type": "relation",
        "id": rid,
        "tags": {"building": "yes", "type": "multipolygon", **(tags or {})},
        "members": members,
    }


def _member(geometry, role="outer", ref=100):
    return {"type": "way", "ref": ref, "role": role, "geometry": geometry}


def test_a_relation_is_built_from_its_member_outlines():
    """A building mapped as a relation (the Duderstadt Center) is extruded from its members."""
    mesh = extrude_buildings({"elements": [_relation([_member(OUTER)])]}, BBOX)
    assert len(mesh.faces) > 0


def test_outlines_that_cannot_be_built_are_skipped_not_crashed_on():
    way = {"type": "way", "id": 1, "tags": {"building": "yes"}, "geometry": OUTER}
    two_points = {
        "type": "way",
        "id": 2,
        "tags": {"building": "yes"},
        "geometry": OUTER[:2],
    }
    no_outline = {"type": "way", "id": 3, "tags": {"building": "yes"}}
    mesh = extrude_buildings({"elements": [way, two_points, no_outline]}, BBOX)
    single = extrude_buildings({"elements": [way]}, BBOX)
    assert len(mesh.faces) == len(single.faces)  # only the good building


def test_confidence_uses_normalized_quality_and_resolution_adequacy():
    # 0.5 and 0.3 against the normalized 0.4 high-confidence threshold.
    raw = np.array([0.5, 0.3, 0.0])
    assert list(clip_confidence_score(raw)) == [OPAQUE, SEE_THROUGH, SEE_THROUGH]
    # 15 source pixels/m supplies 1.5 pixels per 10 cm atlas texel: fully adequate.
    assert resolution_adequacy(15.0, 0.1) == 1.0
    assert resolution_adequacy(3.0, 0.1) == pytest.approx(0.2)
    # A front-on clear image scores highly when adequately resolved, regardless of distance.
    assert confidence_score(1.0, 1.0, 20.0, 0.1) == OPAQUE
    assert confidence_score(0.3, 1.0, 20.0, 0.1) == SEE_THROUGH
    assert confidence_score(1.0, 1.0, 3.0, 0.1) == SEE_THROUGH
