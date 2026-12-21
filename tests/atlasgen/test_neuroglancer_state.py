"""Tests for the Neuroglancer state written when packaging an atlas."""

import json

import numpy as np
import pytest

from brainglobe_atlasapi import descriptors
from brainglobe_atlasapi.atlas_generation import neuroglancer_state as ng
from brainglobe_atlasapi.atlas_generation.stacks import save_template
from brainglobe_atlasapi.atlas_generation.wrapup import (
    _transformations_from_scales,
)

ROOT = descriptors.remote_url_s3_http.format("")


@pytest.fixture
def manifest():
    """Provide a minimal atlas manifest."""
    return {
        "shape": [10, 20, 30],
        "resolution": [25.0, 20.0, 10.0],
        "orientation": "asr",
        "template": {"location": "/templates/example/1_0"},
        "annotation_set": {"location": "/annotation-sets/example/3_0"},
        "terminology": {"location": "/terminologies/example/3_0"},
        "coordinate_space": {"location": "/coordinate-spaces/example/1_0"},
        "additional_references": [],
    }


def hierarchy(counts):
    """Structures with `counts[depth]` regions at each depth of the tree."""
    structures, value = [], 0
    for depth, count in enumerate(counts):
        for _ in range(count):
            value += 1
            structures.append(
                {
                    "id": value,
                    "rgb_triplet": [0, 0, 0],
                    "structure_id_path": list(range(depth + 1)),
                }
            )
    return structures


@pytest.fixture
def structures():
    """Provide three structures with distinct colours."""
    return [
        {"id": 1, "rgb_triplet": [17, 34, 51], "structure_id_path": [1]},
        {"id": 2, "rgb_triplet": [171, 205, 239], "structure_id_path": [1, 2]},
        {"id": 3, "rgb_triplet": [254, 220, 186], "structure_id_path": [1, 3]},
    ]


def test_s3_http_url_encodes_component_paths():
    """Spaces and special characters are percent-encoded, slashes kept."""
    assert ng.s3_http_url("/templates/ref #1? 100% µm/3_1/t.zarr") == (
        f"{ROOT}templates/ref%20%231%3F%20100%25%20%C2%B5m/3_1/t.zarr"
    )


def test_default_segments_fills_the_hierarchy_top_down():
    """Whole levels are taken until the budget overflows, then sampled."""
    structures = hierarchy([1, 10, 50, 200])
    chosen = ng.default_segments(structures, limit=40)

    depths = {s["id"]: len(s["structure_id_path"]) - 1 for s in structures}
    by_depth = [
        sum(1 for value in chosen if depths[value] == depth)
        for depth in range(4)
    ]
    assert len(chosen) == 40
    assert by_depth == [1, 10, 29, 0]
    assert ng.default_segments(structures, limit=40) == chosen


def test_default_segments_keeps_everything_in_a_small_atlas():
    """All structures are shown when there are fewer than the limit."""
    assert len(ng.default_segments(hierarchy([1, 3, 5]), limit=40)) == 9


def test_build_state_layers_colours_and_sources(manifest, structures):
    """Layers stream from S3 and carry the structure colours."""
    state = ng.build_state(manifest, structures, (2.0, 42.0))

    template, annotation, meshes, hemisphere = state["layers"]
    assert template["source"] == (
        f"{ROOT}templates/example/1_0/template.ome.zarr/|zarr3:"
    )
    assert template["shaderControls"]["normalized"]["range"] == [2.0, 42.0]
    assert template["volumeRendering"] == "off"

    precomputed = (
        f"precomputed://{ROOT}annotation-sets/example/3_0/"
        "annotations.precomputed"
    )
    assert annotation["source"][0] == (
        f"{ROOT}annotation-sets/example/3_0/"
        "annotations_compressed.ome.zarr/|zarr3:"
    )
    assert annotation["source"][1]["url"] == precomputed
    assert annotation["source"][1]["subsources"] == {"properties": True}
    assert annotation["segments"] == ["1", "2", "3"]
    assert annotation["segmentColors"]["2"] == "#abcdef"

    assert meshes["name"] == "region meshes"
    assert meshes["source"]["url"] == precomputed
    assert meshes["source"]["subsources"] == {
        "properties": True,
        "mesh": True,
    }
    assert hemisphere["source"].endswith("hemispheres.ome.zarr/|zarr3:")
    assert hemisphere["visible"] is False

    assert [state["dimensions"][axis][0] for axis in "xyz"] == pytest.approx(
        [10e-6, 20e-6, 25e-6]
    )
    assert state["position"] == [15.0, 10.0, 5.0]
    assert len(state["projectionOrientation"]) == 4


def test_build_state_shows_all_regions_in_2d_and_40_meshes_in_3d(manifest):
    """Every region is painted in 2D, but only 40 meshes are shown."""
    structures = hierarchy([1, 10, 50, 200])
    _, annotation, meshes, _ = ng.build_state(
        manifest, structures, (2.0, 42.0)
    )["layers"]

    assert not any(s.startswith("!") for s in annotation["segments"])
    assert len(annotation["segments"]) == len(structures)
    assert sum(not s.startswith("!") for s in meshes["segments"]) == 40
    assert len(meshes["segments"]) == len(structures)


def test_build_state_adds_additional_references_as_hidden_layers(
    manifest, structures
):
    """Each additional reference becomes a hidden image layer."""
    manifest["additional_references"] = [
        {"name": "example-nissl-template", "location": "/templates/nissl/3_0"}
    ]
    state = ng.build_state(manifest, structures, (2.0, 42.0), [(1.0, 7.0)])

    names = [layer["name"] for layer in state["layers"]]
    assert names == [
        "template",
        "example-nissl",
        "annotation",
        "region meshes",
        "hemisphere mask",
    ]
    nissl = state["layers"][1]
    assert nissl["visible"] is False
    assert nissl["shaderControls"]["normalized"]["range"] == [1.0, 7.0]


def test_build_state_omits_unknown_ranges(manifest, structures):
    """Without a known range, Neuroglancer picks its own default."""
    template = ng.build_state(manifest, structures, None)["layers"][0]
    assert "shaderControls" not in template


def test_top_down_orientation_is_a_unit_quaternion():
    """The 3D view rotation is a unit quaternion for valid orientations."""
    quaternion = ng.top_down_orientation("asr")
    assert np.linalg.norm(quaternion) == pytest.approx(1.0)
    assert ng.top_down_orientation("xyz") is None


def test_zarr_range_reads_coarsest_scale(tmp_path):
    """The range comes from the coarsest level of the multiscale image."""
    stack = np.arange(8**3, dtype=np.uint16).reshape(8, 8, 8)
    dest = tmp_path / "templates" / "example" / "1_0"
    save_template(
        [stack, stack[::2, ::2, ::2]],
        dest,
        _transformations_from_scales([[0.025] * 3, [0.05] * 3]),
    )
    low, high = ng.zarr_range(dest / descriptors.V3_TEMPLATE_NAME)
    assert low == 0
    assert high == float(stack[::2, ::2, ::2].max())
    assert ng.zarr_range(tmp_path / "missing.ome.zarr") is None


def test_write_neuroglancer_state_writes_json(tmp_path, manifest, structures):
    """The state file is valid JSON; missing images leave no range set."""
    output = ng.write_neuroglancer_state(
        manifest, structures, tmp_path, tmp_path / "state.json"
    )
    state = json.loads(output.read_text())
    assert state["layers"][0]["name"] == "template"
    assert "shaderControls" not in state["layers"][0]
