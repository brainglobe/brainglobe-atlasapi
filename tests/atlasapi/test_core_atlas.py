"""Test the core Atlas class."""

import contextlib
import shutil
import warnings
from io import StringIO
from unittest.mock import MagicMock

import ngff_zarr as nz
import numpy as np
import pandas as pd
import pytest
from brainglobe_space import AnatomicalSpace

from brainglobe_atlasapi import core
from brainglobe_atlasapi.atlas_generation.wrapup import wrapup_atlas_from_data
from brainglobe_atlasapi.config import get_brainglobe_dir
from brainglobe_atlasapi.core import AdditionalRefDict
from brainglobe_atlasapi.structure_class import StructuresDict


def test_initialization(atlas):
    """Test Atlas class initialization."""
    assert atlas.metadata["name"] == "example_mouse"
    assert (
        atlas.metadata["citation"]
        == "Wang et al 2020, https://doi.org/10.1016/j.cell.2020.04.007"
    )
    assert atlas.metadata["atlas_link"] == "http://www.brain-map.org"
    assert atlas.metadata["species"] == "Mus musculus"
    assert atlas.metadata["symmetric"] is True
    assert atlas.metadata["resolution"] == [100.0, 100.0, 100.0]
    assert atlas.metadata["orientation"] == "asr"
    assert atlas.metadata["shape"] == [132, 80, 114]
    assert atlas.metadata["additional_references"] == []

    assert atlas.orientation == "asr"
    assert atlas.shape == (132, 80, 114)
    assert atlas.resolution == (100.0, 100.0, 100.0)
    assert atlas.shape_um == (13200.0, 8000.0, 11400.0)


def test_additional_ref_dict(atlas):
    """Test AdditionalRefDict class functionality."""
    fake_data = [
        {
            "name": "allen-adult-mouse-stpt-template",
            "version": "2015",
            "location": "/templates/allen-adult-mouse-stpt-template/2015",
        }
    ]

    data_path = get_brainglobe_dir() / "brainglobe-atlasapi"
    add_ref_dict = AdditionalRefDict(
        fake_data, data_path, resolution=(100.0, 100.0, 100.0)
    )

    assert list(add_ref_dict) == ["allen-adult-mouse-stpt-template"]
    assert np.all(
        add_ref_dict["allen-adult-mouse-stpt-template"] == atlas.template
    )

    with pytest.warns(UserWarning, match="No reference named 3"):
        assert add_ref_dict["3"] is None


def test_addition_ref_dict_keys_only(temp_path):
    """Initialize AdditionalRefDict with keys only.

    Parameters
    ----------
    temp_path : Path
        Temporary path for test files.
    """
    fake_data = [
        {
            "name": "allen-adult-mouse-stpt-template",
            "version": "2015",
            "location": "/templates/allen-adult-mouse-stpt-template/2015",
        },
        {
            "name": "another-template",
            "version": "2020",
            "location": "/templates/another-template/2020",
        },
    ]
    add_ref_dict = AdditionalRefDict(
        fake_data, temp_path, resolution=(100.0, 100.0, 100.0)
    )

    assert list(add_ref_dict) == [
        "allen-adult-mouse-stpt-template",
        "another-template",
    ]


@pytest.mark.parametrize(
    "stack_name, val",
    [
        ("template", [[[155, 146], [157, 153]], [[151, 148], [154, 153]]]),
        ("annotation", [[[59, 59], [59, 59]], [[59, 59], [59, 59]]]),
        ("hemispheres", [[[2, 1], [2, 1]], [[2, 1], [2, 1]]]),
    ],
)
def test_stacks(atlas, stack_name, val):
    """Test loading and accessing different atlas stacks.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    stack_name : str
        The name of the stack to test (e.g., "reference", "annotation").
    val : np.ndarray
        Expected values for a specific region within the stack.
    """
    loaded_stack = getattr(atlas, stack_name)
    assert np.allclose(loaded_stack[65:67, 39:41, 56:58], val)


def test_structures(atlas):
    """Test the structures dictionary and retrieval methods.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    assert {s["acronym"]: k for k, s in atlas.structures.items()} == {
        "root": 997,
        "grey": 8,
        "CH": 567,
        "CTX": 688,
        "CTXpl": 695,
        "Isocortex": 315,
        "FRP": 184,
        "FRP1": 68,
    }
    assert atlas._get_from_structure([997, 8, 567], "acronym") == [
        "root",
        "grey",
        "CH",
    ]


@pytest.mark.parametrize(
    "coords", [[39.0, 36.0, 57.0], (39, 36, 57), np.array([39.0, 36.0, 57.0])]
)
def test_data_from_coords(atlas, coords):
    """Test retrieving structure and hemisphere information from coordinates.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    coords : list, tuple, or np.ndarray
        Coordinates to query.
    """
    res = atlas.resolution
    assert atlas.structure_from_coords(coords) == 997
    assert atlas.structure_from_coords(coords, as_acronym=True) == "root"
    assert (
        atlas.structure_from_coords(
            [c * r for c, r in zip(coords, res)], microns=True, as_acronym=True
        )
        == "root"
    )
    assert atlas.hemisphere_from_coords(coords) == atlas.left_hemisphere_value
    assert atlas.hemisphere_from_coords(coords, as_string=True) == "left"
    assert (
        atlas.hemisphere_from_coords(
            [c * r for c, r in zip(coords, res)], microns=True, as_string=True
        )
        == "left"
    )


def test_data_from_coords_out_of_brain(
    atlas,
):
    """Test querying coordinates outside the atlas boundaries.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    coords = (1, 1, 1)
    key_error_string = "Outside atlas"

    assert atlas.structure_from_coords(coords) == 0
    assert atlas.structure_from_coords(coords, microns=True) == 0

    assert (
        atlas.structure_from_coords(coords, as_acronym=True)
        == key_error_string
    )
    assert (
        atlas.structure_from_coords(coords, microns=True, as_acronym=True)
        == key_error_string
    )


def test_data_from_coords_out_of_brain_with_hierarchy_lev(atlas):
    """Querying an unannotated voxel with hierarchy_lev returns the same
    fallback as without it instead of raising KeyError.
    """
    coords = (1, 1, 1)

    assert atlas.structure_from_coords(coords, hierarchy_lev=1) == 0
    assert (
        atlas.structure_from_coords(coords, as_acronym=True, hierarchy_lev=1)
        == "Outside atlas"
    )


def test_hemisphere_from_coords_unannotated_voxel(atlas):
    """Querying a background hemisphere voxel (0) does not wrap to 'right'."""
    coords = (1, 1, 1)
    atlas._hemispheres = np.zeros(atlas.shape, dtype=np.uint8)
    assert atlas.hemisphere_from_coords(coords) == 0
    assert (
        atlas.hemisphere_from_coords(coords, as_string=True) == "Outside atlas"
    )

    atlas._hemispheres[coords] = atlas.right_hemisphere_value
    assert atlas.hemisphere_from_coords(coords, as_string=True) == "right"

    atlas._hemispheres[coords] = 99
    with pytest.raises(ValueError, match="Unexpected hemisphere label"):
        atlas.hemisphere_from_coords(coords, as_string=True)


def test_data_from_coords_with_hierarchy_lev(atlas):
    """Querying an annotated voxel with hierarchy_lev returns the ancestor at
    that level.
    """
    coords = (39, 36, 57)

    assert atlas.structure_from_coords(coords, hierarchy_lev=0) == 997
    assert (
        atlas.structure_from_coords(coords, as_acronym=True, hierarchy_lev=0)
        == "root"
    )


@pytest.mark.parametrize(
    "coords, microns",
    [
        pytest.param((-1, 23, 52), False, id="negative voxel"),
        pytest.param((60, 40, -1), False, id="negative voxel, last axis"),
        pytest.param((6000, 4000, -50), True, id="negative microns"),
        pytest.param(
            (6000, 4000, -150), True, id="negative microns beyond one voxel"
        ),
        pytest.param((132, 23, 52), False, id="past the end"),
    ],
)
def test_data_from_coords_outside_stack(atlas, coords, microns):
    """Coordinates outside the stack raise rather than wrap around.

    Negative voxel indices used to index from the end of the stack, and
    negative coordinates closer than one voxel to the origin were
    truncated to voxel 0, so both silently returned data from inside it.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    coords : tuple
        Coordinates outside the (132, 80, 114) example atlas stack.
    microns : bool
        Whether ``coords`` are in microns.
    """
    with pytest.raises(IndexError, match="outside the atlas stack"):
        atlas.structure_from_coords(coords, microns=microns)
    with pytest.raises(IndexError, match="outside the atlas stack"):
        atlas.hemisphere_from_coords(coords, microns=microns)


def test_meshfile_from_id(atlas):
    """Test retrieving mesh file paths from structure IDs.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    mesh_root_path = (
        atlas.root_dir
        / atlas.metadata["annotation_set"]["location"][1:]
        / "annotations.precomputed"
        / "mesh"
    )
    assert atlas.meshfile_from_structure("CH") == mesh_root_path / "567"
    assert atlas.root_meshfile() == mesh_root_path / "997"


def test_root_meshfile_without_a_root_acronym(atlas):
    """The root mesh resolves by identity, not by the acronym "root".

    Only one atlas-assets terminology names its root "root"; the others
    use "brain", "mouse" or "NS".

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    expected = atlas.root_meshfile()

    renamed = [
        {k: v for k, v in structure.items() if k != "mesh"}
        for structure in atlas.structures.values()
    ]
    for structure in renamed:
        if structure["acronym"] == "root":
            structure["acronym"] = "NS"
    atlas.structures = StructuresDict(renamed)

    assert "root" not in atlas.structures.acronym_to_id_map
    assert atlas.root_meshfile() == expected


def test_mesh_from_id(atlas):
    """Test loading mesh objects from structure IDs.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    mesh = atlas.structures[567]["mesh"]
    assert np.allclose(mesh.points[0], [7795.2515, 5022.5635, 9309.463])

    mesh = atlas.mesh_from_structure(567)
    assert np.allclose(mesh.points[0], [7795.2515, 5022.5635, 9309.463])

    mesh = atlas.root_mesh()
    assert np.allclose(mesh.points[0], [10229.547, 1233.6494, 3263.8508])


def test_lookup_df(atlas):
    """Test the lookup DataFrame property.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    df_lookup = atlas.lookup_df
    df = pd.DataFrame(
        dict(
            acronym=[
                "root",
                "grey",
                "CH",
                "CTX",
                "CTXpl",
                "Isocortex",
                "FRP",
                "FRP1",
            ],
            id=[997, 8, 567, 688, 695, 315, 184, 68],
            name=[
                "root",
                "Basic cell groups and regions",
                "Cerebrum",
                "Cerebral cortex",
                "Cortical plate",
                "Isocortex",
                "Frontal pole, cerebral cortex",
                "Frontal pole, layer 1",
            ],
        )
    )

    assert all(df_lookup == df)


def test_hierarchy(atlas):
    """Test the hierarchy property and its string representation.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    hier = atlas.hierarchy
    temp_stdout = StringIO()
    with contextlib.redirect_stdout(temp_stdout):
        print(hier)
    output = temp_stdout.getvalue().strip()
    assert output == (
        "root (997)\n└── grey (8)\n    └── CH (567)\n        "
        "└── CTX (688)\n            └── CTXpl (695)\n                "
        "└── Isocortex (315)\n                    └── FRP (184)\n"
        "                        └── FRP1 (68)"
    )

    assert {k: v.tag for k, v in hier.nodes.items()} == {
        997: "root (997)",
        8: "grey (8)",
        567: "CH (567)",
        688: "CTX (688)",
        695: "CTXpl (695)",
        315: "Isocortex (315)",
        184: "FRP (184)",
        68: "FRP1 (68)",
    }


def test_descendants(atlas):
    """Test retrieving ancestors and descendants of a structure.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    anc = atlas.get_structure_ancestors("CH")
    assert anc == ["root", "grey"]

    desc = atlas.get_structure_descendants("root")
    assert desc == ["grey", "CH", "CTX", "CTXpl", "Isocortex", "FRP", "FRP1"]


def test_odd_hemisphere_size(atlas):
    """Test hemisphere stack handling with an odd Z-axis size.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    atlas.metadata["shape"] = [132, 80, 115]
    assert atlas.hemispheres.shape == (132, 80, 115)
    assert (atlas.hemispheres[:, :, 57] == 2).all()
    assert (atlas.hemispheres[:, :, 58] == 1).all()


def test_even_hemisphere_size(atlas):
    """Test hemisphere stack handling with an even Z-axis size.

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    """
    assert atlas.hemispheres.shape == (132, 80, 114)
    assert (atlas.hemispheres[:, :, 56] == 2).all()
    assert (atlas.hemispheres[:, :, 57] == 1).all()


def test_synthesized_hemispheres_follow_left_origin(atlas, monkeypatch):
    """An "l" origin on the frontal axis puts the left half first.

    atlas-assets atlases are "asl", so index 0 on the frontal axis is the
    left side, unlike BrainGlobe's "asr".

    Parameters
    ----------
    atlas : brainglobe_atlasapi.core.Atlas
        The atlas fixture.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to swap in an "asl" space.
    """
    monkeypatch.setattr(atlas, "space", AnatomicalSpace("asl"))
    assert (atlas.hemispheres[:, :, 56] == atlas.left_hemisphere_value).all()
    assert (atlas.hemispheres[:, :, 57] == atlas.right_hemisphere_value).all()


@pytest.mark.parametrize(
    "atlas_fixture",
    [
        pytest.param("asymmetric_atlas", id="asymmetric"),
        pytest.param("atlas", id="symmetric"),
    ],
)
def test_hemispheres_reads_tiff(atlas_fixture, request, mocker):
    """Read TIFF for asymmetric atlas hemispheres.

    Parameters
    ----------
    atlas_fixture : str
        Name of the atlas fixture to use ("asymmetric_atlas" or "atlas").
    request : pytest.FixtureRequest
        Pytest request fixture to get fixture values.
    mocker : pytest_mock.plugin.MockerFixture
        The mocker fixture.
    """
    atlas = request.getfixturevalue(atlas_fixture)
    mock_hemispheres = np.zeros(atlas.metadata["shape"], dtype=np.uint8)
    mock_hemispheres_multiscale = nz.to_multiscales(
        mock_hemispheres, scale_factors=1
    )
    mock_hemispheres_multiscale.metadata.datasets[0].path = "s0"
    mocker.patch(
        "brainglobe_atlasapi.core.nz.from_ngff_zarr",
        return_value=mock_hemispheres_multiscale,
    )
    _ = atlas.hemispheres
    if atlas.metadata["symmetric"]:
        core.nz.from_ngff_zarr.assert_not_called()
    elif atlas.metadata["symmetric"] is False:
        core.nz.from_ngff_zarr.assert_called_once()


def test_get_structures_at_hierarchy_level_as_acronym(atlas):
    """Test basic usage returning acronyms."""
    result = atlas.get_structures_at_hierarchy_level(
        "root", 1, as_acronym=True
    )
    assert result == ["grey"]


def test_get_structures_at_hierarchy_level_as_id(atlas):
    """Test basic usage returning IDs."""
    result = atlas.get_structures_at_hierarchy_level("root", 1)
    assert result == [8]


def test_get_structures_at_hierarchy_level_numeric_input(atlas):
    """Test that numeric structure IDs work."""
    result = atlas.get_structures_at_hierarchy_level(997, 1)
    assert result == [8]


def test_get_structures_at_hierarchy_level_zero(atlas):
    """Test that level 0 returns root."""
    result = atlas.get_structures_at_hierarchy_level(
        "root", 0, as_acronym=True
    )
    assert result == ["root"]


def test_get_structures_at_hierarchy_level_multiple_levels(atlas):
    """Test querying at different hierarchy levels."""
    result = atlas.get_structures_at_hierarchy_level(
        "root", 2, as_acronym=True
    )
    assert result == ["CH"]


def test_get_structures_at_hierarchy_level_none(atlas):
    """Test that hierarchy_level=None returns all structures in BFS order."""
    result = atlas.get_structures_at_hierarchy_level(
        "root", None, as_acronym=True
    )
    assert result == [
        "root",
        "grey",
        "CH",
        "CTX",
        "CTXpl",
        "Isocortex",
        "FRP",
        "FRP1",
    ]


def test_get_structures_at_hierarchy_level_invalid_structure(atlas):
    """Test error handling for invalid structure."""
    with pytest.raises(KeyError, match=r"not found"):
        atlas.get_structures_at_hierarchy_level("INVALID", 1)


def test_get_structures_at_hierarchy_level_negative_level(atlas):
    """Test error handling for negative hierarchy level."""
    with pytest.raises(ValueError, match=r"must be non-negative"):
        atlas.get_structures_at_hierarchy_level("root", -1)


def test_get_structures_at_hierarchy_level_wrong_type(atlas):
    """Test error handling for wrong hierarchy_level type."""
    with pytest.raises(ValueError, match=r"must be an int or None"):
        atlas.get_structures_at_hierarchy_level("root", "2")


def test_get_structures_at_hierarchy_level_too_deep(atlas):
    """Test error handling when hierarchy level exceeds structure depth."""
    with pytest.raises(ValueError, match=r"no descendants at hierarchy level"):
        atlas.get_structures_at_hierarchy_level("root", 10)


def test_get_structures_at_hierarchy_level_leaf_node(atlas):
    """Test that querying a leaf node with hierarchy_level=0 returns root."""
    # CH is the deepest node in the test atlas
    result = atlas.get_structures_at_hierarchy_level("CH", 0)
    assert result == [997]  # root ID


@pytest.fixture(scope="module")
def atlas_with_masks(tmp_path_factory, mask_structures, tetrahedron_mesh_file):
    """Create a minimal 3-structure atlas with annotations.ome.zarr via wrapup.

    Structure tree: root (999) → region_a (1) → leaf_b (2)
    Post-order mapping: leaf_b→0, region_a→1, root→2

    Annotation (15x15x15):
      - [0,0,0] = 1  (region_a)
      - [0,0,1] = 2  (leaf_b)
      - rest   = 999 (root)
    """
    working_dir = tmp_path_factory.mktemp("atlas_masks")
    shape = (15, 15, 15)
    reference = np.full(shape, 200, dtype=np.uint16)
    annotation = np.full(shape, 999, dtype=np.uint32)
    annotation[0, 0, 0] = 1
    annotation[0, 0, 1] = 2

    meshes = {
        999: tetrahedron_mesh_file,
        1: tetrahedron_mesh_file,
        2: tetrahedron_mesh_file,
    }

    wrapup_atlas_from_data(
        atlas_name="mask_test",
        atlas_minor_version="0",
        citation="unpublished",
        atlas_link="https://example.com",
        species="Mus musculus",
        resolution=(25, 25, 25),
        orientation="asr",
        root_id=999,
        reference_stack=reference,
        annotation_stack=annotation,
        structures_list=mask_structures,
        meshes_dict=meshes,
        working_dir=working_dir,
    )

    manifests = list(
        (working_dir / "brainglobe-atlasapi" / "atlases").glob(
            "**/manifest.json"
        )
    )
    assert len(manifests) == 1
    return core.Atlas(manifests[0])


def test_get_structure_mask_returns_binary_uint8(atlas_with_masks):
    """get_structure_mask returns a uint8 array with values 0 or 1."""
    mask = atlas_with_masks.get_structure_mask("leaf_b")
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1})


def test_get_structure_mask_leaf_correct_voxels(atlas_with_masks):
    """Leaf mask has exactly the voxels assigned to that structure."""
    mask = atlas_with_masks.get_structure_mask("leaf_b")
    assert mask[0, 0, 1] == 1
    assert mask.sum() == 1


def test_get_structure_mask_parent_includes_children(atlas_with_masks):
    """Parent mask includes its own voxels plus all descendant voxels."""
    mask = atlas_with_masks.get_structure_mask("region_a")
    assert mask[0, 0, 0] == 1
    assert mask[0, 0, 1] == 1
    assert mask.sum() == 2


def test_get_structure_mask_raises_for_unknown_structure(atlas_with_masks):
    """get_structure_mask raises KeyError for an unknown structure."""
    with pytest.raises(KeyError):
        atlas_with_masks.get_structure_mask("nonexistent_region")


def test_get_structure_mask_downloads_once_and_caches(atlas, monkeypatch):
    """A mask is downloaded from S3 once and reused from the local cache."""
    structure_id = 8
    index = atlas._annotation_mapping[structure_id]
    multiscale = nz.from_ngff_zarr(atlas._annotation_masks_path)
    dataset_path = multiscale.metadata.datasets[
        atlas._annotation_masks_pyramid_level
    ].path
    chunk_dir = atlas._annotation_masks_path / dataset_path / "c" / str(index)

    # Start from a clean slate so the first call genuinely downloads.
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)

    try:
        # First call downloads the mask from S3.
        mask = atlas.get_structure_mask(structure_id)
        assert chunk_dir.exists()
        assert mask.sum() > 0

        # Second call must reuse the cache and not hit S3 again.
        mock_get = MagicMock()
        monkeypatch.setattr(atlas.fs, "get", mock_get)
        atlas.get_structure_mask(structure_id)
        mock_get.assert_not_called()
    finally:
        # Remove the on-demand chunk we materialised; it re-downloads lazily.
        if chunk_dir.exists():
            shutil.rmtree(chunk_dir)


def test_atlas_passes_fn_update_to_additional_references(atlas):
    """`Atlas` hands `fn_update` to the lazily fetched additional references.

    The template, annotation and hemispheres are fetched from `Atlas` itself,
    but an additional reference is downloaded later by `AdditionalRefDict`,
    which is a separate object. It therefore needs the handler passed into it,
    otherwise that download reports nothing.
    """

    def handler(completed, total):
        return None

    manifest_path = atlas.brainglobe_dir / atlas.local_full_name
    core_atlas = core.Atlas(manifest_path, fn_update=handler)

    assert core_atlas.fn_update is handler
    assert core_atlas.additional_references.fn_update is handler


def test_hemispheres_synthesized_when_asset_absent(atlas, monkeypatch):
    """An asymmetric atlas synthesizes when the bucket holds no asset.

    The example atlas has no cached hemispheres asset, so forcing the
    bucket check to report absence exercises the synthesis branch.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        Default test atlas fixture.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to force the asymmetric, asset-free combination.
    """
    monkeypatch.setitem(atlas.metadata, "symmetric", False)
    atlas._hemispheres = None

    def fail(*args, **kwargs):
        raise AssertionError("no remote fetch should be attempted")

    monkeypatch.setattr(atlas.fs, "get", fail)
    monkeypatch.setattr(atlas.fs, "exists", lambda path: False)

    hemispheres = atlas.hemispheres

    assert hemispheres.shape == tuple(atlas.metadata["shape"])
    assert set(np.unique(hemispheres)) <= {1, 2}


def test_orientation_read_from_metadata(atlas, monkeypatch):
    """Orientation comes from metadata, not a hardcoded constant.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        Default test atlas fixture.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to set a non-default orientation.
    """
    assert atlas.orientation == "asr"
    monkeypatch.setitem(atlas.metadata, "orientation", "asl")
    assert atlas.orientation == "asl"


def test_non_asr_orientation_warns(atlas_assets_atlas):
    """Loading an atlas not stored in 'asr' warns, naming its orientation.

    Parameters
    ----------
    atlas_assets_atlas : BrainGlobeAtlas
        Allen atlas-assets atlas, stored as 'asl'.
    """
    manifest = (
        atlas_assets_atlas.brainglobe_dir / atlas_assets_atlas.local_full_name
    )
    with pytest.warns(UserWarning, match="stored in 'asl' orientation"):
        core.Atlas(manifest, resolution=100)


def test_asr_orientation_does_not_warn(atlas):
    """Loading an atlas stored in 'asr' raises no orientation warning.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        Default test atlas fixture.
    """
    manifest = atlas.brainglobe_dir / atlas.local_full_name
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        core.Atlas(manifest)
    assert not [w for w in caught if "orientation" in str(w.message)]
