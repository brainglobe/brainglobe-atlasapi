"""Small root-mesh clipping fixtures requiring no atlas downloads."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from brainglobe_atlasapi.atlas_generation.validate_atlases import (
    get_all_validation_functions,
    validate_mesh_matches_image_extents,
    validate_root_mesh_not_clipped,
)


@pytest.fixture(scope="session", autouse=True)
def setup_preexisting_local_atlases():
    """Avoid downloading atlases for synthetic tests."""
    yield


@pytest.fixture(scope="session", autouse=True)
def mock_brainglobe_user_folders():
    """Avoid user-folder setup for tests without disk access."""
    yield


def atlas_with_bounds(spacing, low, high):
    """Return a solid annotation and a box mesh in physical coordinates."""
    annotation = np.zeros((20, 20, 20), dtype=np.uint8)
    annotation[:16, :16, :16] = 1
    points = np.array(list(product(*zip(low, high)))) * spacing
    return SimpleNamespace(
        annotation=annotation,
        resolution=spacing,
        mesh_from_structure=lambda _: SimpleNamespace(points=points),
    )


@pytest.mark.parametrize("spacing", [(1, 1, 1), (2, 3, 5)])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_clipping_below_old_extent_tolerance(spacing, axis, side):
    """A three-voxel loss passes the old check but is still clipping."""
    low, high = np.zeros(3), np.full(3, 15.0)
    if side == "lower":
        low[axis] += 3
    else:
        high[axis] -= 3
    atlas = atlas_with_bounds(spacing, low, high)
    assert validate_mesh_matches_image_extents(atlas)
    with pytest.raises(AssertionError, match=f"axis {axis}, {side}"):
        validate_root_mesh_not_clipped(atlas)


@pytest.mark.parametrize("inset", [0, 0.5, 2])
def test_valid_boundary_mesh(inset):
    """Touching the image boundary alone must not fail validation."""
    atlas = atlas_with_bounds((2, 3, 5), [inset] * 3, [15 - inset] * 3)
    assert validate_root_mesh_not_clipped(atlas)


@pytest.mark.parametrize("tolerance", [-1, np.nan, np.inf])
def test_invalid_tolerance(tolerance):
    """Reject unusable tolerance values."""
    with pytest.raises(ValueError, match="finite and nonnegative"):
        validate_root_mesh_not_clipped(None, tolerance)


def test_clipping_validator_registered():
    """Include the new check in normal atlas validation."""
    assert validate_root_mesh_not_clipped in get_all_validation_functions()


@pytest.mark.parametrize("empty", ["annotation", "mesh"])
def test_empty_data_fails_clearly(empty):
    """Reject inputs without meaningful extents."""
    atlas = atlas_with_bounds((1, 1, 1), [0] * 3, [15] * 3)
    if empty == "annotation":
        atlas.annotation[:] = 0
    else:
        atlas.mesh_from_structure = lambda _: SimpleNamespace(
            points=np.empty((0, 3))
        )
    with pytest.raises(AssertionError, match="empty|no nonzero"):
        validate_root_mesh_not_clipped(atlas)
