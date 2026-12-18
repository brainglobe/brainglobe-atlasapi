"""Test atlas validation functions."""

import copy
import os
import re

import numpy as np
import pytest
import tifffile

from brainglobe_atlasapi import BrainGlobeAtlas
from brainglobe_atlasapi.atlas_generation.validate_atlases import (
    _assert_close,
    catch_missing_mesh_files,
    catch_missing_structures,
    get_all_validation_functions,
    validate_additional_references,
    validate_annotation_regions_in_hierarchy,
    validate_annotation_symmetry,
    validate_atlas_files,
    validate_atlas_name,
    validate_atlas_name_listed,
    validate_image_dimensions,
    validate_mesh_matches_image_extents,
    validate_metadata,
    validate_nested_metadata_structure,
    validate_template_image_pixels,
    validate_unique_acronyms,
)
from brainglobe_atlasapi.config import get_brainglobe_dir
from brainglobe_atlasapi.core import AdditionalRefDict
from brainglobe_atlasapi.structure_class import StructuresDict


@pytest.fixture
def atlas():
    """Provide a small atlas for testing.
    Tests assume this atlas is valid.

    Returns
    -------
    BrainGlobeAtlas
        A BrainGlobeAtlas instance for testing.
    """
    return BrainGlobeAtlas(
        "kim_dev_mouse_e11-5_mri-adc_31.5um", check_latest=False
    )


@pytest.fixture
def atlas_with_bad_reference_file():
    """Provide an invalid version of the Allen Mouse atlas for testing.
    The atlas will have a misnamed template file that won't be found by
    the API. Restore the original file name after tests complete.

    Yields
    ------
    BrainGlobeAtlas
        An invalid BrainGlobeAtlas instance for testing.
    """
    good_name = get_brainglobe_dir() / "allen_mouse_100um_v1.2/reference.tiff"
    bad_name = (
        get_brainglobe_dir() / "allen_mouse_100um_v1.2/reference_bad.tiff"
    )
    os.rename(good_name, bad_name)
    yield BrainGlobeAtlas("allen_mouse_100um", check_latest=False)
    os.rename(bad_name, good_name)


@pytest.fixture
def atlas_with_bad_reference_tiff_content():
    """Provide an invalid version of the Allen Mouse atlas for testing.
    The atlas will have a misnamed template file that won't be found
    by the API. Restore the original file after tests complete.

    Yields
    ------
    BrainGlobeAtlas
        An invalid BrainGlobeAtlas instance for testing.
    """
    BrainGlobeAtlas(
        "allen_mouse_100um", check_latest=False
    )  # ensure atlas is locally downloaded
    actual_name = (
        get_brainglobe_dir() / "allen_mouse_100um_v1.2/reference.tiff"
    )
    backup_name = (
        get_brainglobe_dir() / "allen_mouse_100um_v1.2/reference_backup.tiff"
    )
    os.rename(actual_name, backup_name)
    too_small_reference = np.ones((3, 3, 3), dtype=np.uint16)
    tifffile.imwrite(actual_name, too_small_reference)
    yield BrainGlobeAtlas("allen_mouse_100um", check_latest=False)
    os.remove(actual_name)
    os.rename(backup_name, actual_name)


@pytest.fixture
def atlas_with_missing_structure():
    """Provide an atlas with a manually removed structure for testing.

    Returns
    -------
    BrainGlobeAtlas
        A modified BrainGlobeAtlas instance with a missing structure.
    """
    atlas = BrainGlobeAtlas("osten_mouse_100um", check_latest=False)
    modified_structures = atlas.structures.copy()
    modified_structures.pop(688)

    modified_atlas = BrainGlobeAtlas("osten_mouse_100um", check_latest=False)
    modified_atlas.structures = modified_structures
    return modified_atlas


@pytest.fixture
def atlas_with_valid_additional_reference():
    """Provide a testing-only version of the Allen Mouse atlas with
    a valid additional reference.

    The instance of the atlas returned has an additional reference
    consisting of an array of 1s, of the correct size.
    Remove the additional reference file after tests complete.

    Yields
    ------
    BrainGlobeAtlas
        A BrainGlobeAtlas instance with a valid additional reference.
    """
    allen_100 = BrainGlobeAtlas(
        "allen_mouse_100um", check_latest=False
    )  # ensure atlas is locally downloaded
    additional_reference_name = (
        get_brainglobe_dir()
        / "allen_mouse_100um_v1.2/mock_additional_reference.tiff"
    )
    additional_reference = np.ones(allen_100.reference.shape, dtype=np.uint16)
    allen_100.additional_references = AdditionalRefDict(
        ["mock_additional_reference"],
        data_path=get_brainglobe_dir() / "allen_mouse_100um_v1.2",
    )
    tifffile.imwrite(additional_reference_name, additional_reference)
    yield allen_100
    os.remove(additional_reference_name)


@pytest.fixture
def atlas_with_reference_matching_additional_reference():
    """Provide an invalid version of the Allen Mouse atlas for testing.

    The atlas has an additional reference containing the same data as the main
    reference image. Remove the additional reference file after tests complete.

    Yields
    ------
    BrainGlobeAtlas
        An invalid BrainGlobeAtlas instance with a duplicate additional
        reference.
    """
    allen_100 = BrainGlobeAtlas(
        "allen_mouse_100um", check_latest=False
    )  # ensure atlas is locally downloaded
    additional_reference_name = (
        get_brainglobe_dir()
        / "allen_mouse_100um_v1.2/mock_additional_reference.tiff"
    )
    additional_reference = allen_100.reference
    allen_100.additional_references = AdditionalRefDict(
        ["mock_additional_reference"],
        data_path=get_brainglobe_dir() / "allen_mouse_100um_v1.2",
    )
    tifffile.imwrite(additional_reference_name, additional_reference)
    yield allen_100
    os.remove(additional_reference_name)


@pytest.mark.xfail(
    reason="This test is currently failing as the validation functions "
    "have not been updated to work with the new atlas structure."
)
def test_valid_atlas_passes_all_validations(atlas):
    """Check all validation functions return True for a valid atlas.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        A valid BrainGlobeAtlas instance.
    """
    validation_functions = get_all_validation_functions()
    for validation_function in validation_functions:
        assert validation_function(atlas), (
            f"Function {validation_function.__name__} fails on valid atlas."
        )


def test_validate_mesh_matches_image_extents_negative(mocker, atlas):
    """Verify `validate_mesh_matches_image_extents` fails for
    mismatched extents.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Mocker fixture for patching.
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    """
    flipped_annotation_image = np.transpose(atlas.annotation)
    mocker.patch(
        "brainglobe_atlasapi.BrainGlobeAtlas.annotation",
        new_callable=mocker.PropertyMock,
        return_value=flipped_annotation_image,
    )
    with pytest.raises(
        AssertionError, match="differ by more than 10 times pixel size"
    ):
        validate_mesh_matches_image_extents(atlas)


@pytest.mark.xfail(
    reason="This test is currently failing as the validation functions "
    "have not been updated to work with the new atlas structure."
)
def test_invalid_atlas_path(atlas_with_bad_reference_file):
    """Verify `validate_atlas_files` raises an error for a missing
    reference file.

    Parameters
    ----------
    atlas_with_bad_reference_file : BrainGlobeAtlas
        An atlas instance with a bad reference file path.
    """
    with pytest.raises(AssertionError, match="Expected file not found"):
        validate_atlas_files(atlas_with_bad_reference_file)


def test_validate_atlas_name_not_listed():
    """Verify `validate_atlas_name_listed` fails for names not in
    atlas_name.py.
    """

    class DummyAtlas:
        atlas_name = "unlisted_atlas_1um"

    with pytest.raises(AssertionError, match="not listed in atlas_name.py"):
        validate_atlas_name_listed(DummyAtlas())


def test_validate_atlas_name_listed_passes():
    """Verify `validate_atlas_name_listed` passes for listed atlas names."""

    class DummyAtlas:
        atlas_name = "example_mouse_100um"

    assert validate_atlas_name_listed(DummyAtlas())


def test_assert_close():
    """Verify `_assert_close` returns True for close values."""
    assert _assert_close(99.5, 8, 10)


def test_assert_close_negative():
    """Verify `_assert_close` raises an error for values not close enough."""
    with pytest.raises(
        AssertionError, match="differ by more than 10 times pixel size"
    ):
        _assert_close(99.5, 30, 2)


def test_catch_missing_mesh_files():
    """Test `catch_missing_mesh_files` raises an error for missing mesh files.

    Expected behaviour:
    For "allen_mouse_100um", structure 545 does not have an obj file,
    so this validation function should fail and raise an error.
    """
    atlas_with_missing_mesh_file = BrainGlobeAtlas(
        "allen_mouse_100um", check_latest=False
    )
    with pytest.raises(
        AssertionError,
        match=r"Structures with IDs \[.*?\] are in the atlas, "
        "but don't have a corresponding mesh file.",
    ):
        catch_missing_mesh_files(atlas_with_missing_mesh_file)


@pytest.mark.xfail(
    reason="This test is currently failing as the validation functions "
    "have not been updated to work with the new atlas structure."
)
def test_catch_missing_structures(atlas_with_missing_structure):
    """Test `catch_missing_structures` raises an error for orphan mesh files.

    Verify that an error is raised when there is at least one mesh file that
    does not have a corresponding structure in the atlas.

    Parameters
    ----------
    atlas_with_missing_structure : BrainGlobeAtlas
        An atlas instance with a missing structure.
    """
    with pytest.raises(
        AssertionError,
        match=r"Structures with IDs \[.*?\] have a mesh file, "
        "but are not accessible through the atlas.",
    ):
        catch_missing_structures(atlas_with_missing_structure)


@pytest.mark.xfail(
    reason="This test is currently failing as the validation functions "
    "have not been updated to work with the new atlas structure."
)
def test_atlas_image_dimensions_match_negative(
    atlas_with_bad_reference_tiff_content,
):
    """Check that an atlas with different annotation and reference
    dimensions is flagged by the validation.

    Parameters
    ----------
    atlas_with_bad_reference_tiff_content : BrainGlobeAtlas
        An atlas instance with mismatched image dimensions.
    """
    with pytest.raises(
        AssertionError,
        match=r"Annotation and reference image have different dimensions.*",
    ):
        validate_image_dimensions(atlas_with_bad_reference_tiff_content)


@pytest.mark.xfail(
    reason="This test is currently failing as the validation functions "
    "have not been updated to work with the new atlas structure."
)
def test_atlas_additional_reference_same(
    atlas_with_reference_matching_additional_reference,
):
    """Check that an atlas with a duplicate additional reference
    fails the validation.

    Parameters
    ----------
    atlas_with_reference_matching_additional_reference : BrainGlobeAtlas
        An atlas instance where the additional reference matches the
        main reference.
    """
    with pytest.raises(
        AssertionError,
        match=r"Additional reference is not different to main reference.",
    ):
        validate_additional_references(
            atlas_with_reference_matching_additional_reference
        )


def test_badly_scaled_reference_fails(mocker, atlas):
    """Check that an atlas with only ones as reference image fails.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Mocker fixture for patching.
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    """
    invalid_reference = np.ones_like(atlas.template)
    mocker.patch(
        "brainglobe_atlasapi.BrainGlobeAtlas.template",
        new_callable=mocker.PropertyMock,
        return_value=invalid_reference,
    )
    with pytest.raises(
        AssertionError,
        match=r"Template image is likely wrongly rescaled to.",
    ):
        validate_template_image_pixels(atlas)


def test_asymmetrical_annotation_fails(mocker, atlas):
    """Check that an atlas with LR annotation mismatch fails validation.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Mocker fixture for patching.
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    """
    asymmetrical_lr_labels = atlas.annotation.copy()
    midsagittal_index = asymmetrical_lr_labels.shape[2] // 2
    asymmetrical_lr_labels[:, :, midsagittal_index:] += 1

    mocker.patch(
        "brainglobe_atlasapi.BrainGlobeAtlas.annotation",
        new_callable=mocker.PropertyMock,
        return_value=asymmetrical_lr_labels,
    )
    with pytest.raises(
        AssertionError,
        match=r"Annotation labels are asymmetric.",
    ):
        validate_annotation_symmetry(atlas)


@pytest.mark.parametrize("width", ["odd", "even"])
def test_odd_and_even_pass_atlas_symmetry(mocker, atlas, width):
    """Ensure odd- and even-width atlases pass symmetry validation."""
    # create a mirror image atlas of ascending and descending values
    hemisphere = np.zeros((50, 50, 50))
    hemisphere[:, :, :] = np.arange(50)
    annotation = np.concatenate(
        (hemisphere, hemisphere[:, :, ::-1]),
        axis=2,
    )

    if width == "odd":
        annotation = np.insert(annotation, 50, 0, axis=2)

    mocker.patch(
        "brainglobe_atlasapi.BrainGlobeAtlas.annotation",
        new_callable=mocker.PropertyMock,
        return_value=annotation,
    )

    validate_annotation_symmetry(atlas)


@pytest.mark.parametrize(
    "atlas_name, should_pass, error_message",
    [
        pytest.param(
            "CONTAINS_CAPITALS_1um",
            False,
            "cannot contain capitals.",
            id="upper case",
        ),
        pytest.param(
            "contains_inv@lid_character_1um",
            False,
            "contains invalid characters.",
            id="invalid character (@)",
        ),
        pytest.param(
            "10um_atlas_name_does_not_end_with_resolution",
            False,
            "should end with a valid resolution (e.g., 5um, 1.5mm).",
            id="doesn't end with resolution",
        ),
        pytest.param(
            "atlas_name_with_invalid_resolution_100m",
            False,
            "should end with a valid resolution (e.g., 5um, 1.5mm).",
            id="invalid resolution (100m)",
        ),
        pytest.param("valid_name_100um", True, None, id="valid_name_100um"),
        pytest.param("valid-name_1mm", True, None, id="valid-name_1mm"),
    ],
)
def test_validate_atlas_name(atlas_name, should_pass, error_message):
    """Check various atlas name validation cases.

    Parameters
    ----------
    atlas_name : str
        The name of the atlas to test.
    should_pass : bool
        True if the validation should pass, False otherwise.
    error_message : str, optional
        The expected error message if validation fails, by default None.
    """
    atlas = object.__new__(BrainGlobeAtlas)
    atlas.atlas_name = atlas_name
    if should_pass:
        assert validate_atlas_name(atlas)
    else:
        error_message = f"Atlas name {atlas_name} " + error_message
        with pytest.raises(AssertionError, match=re.escape(error_message)):
            validate_atlas_name(atlas)


@pytest.mark.parametrize(
    ["metadata", "expected_output", "error_message"],
    [
        pytest.param(
            {
                "key": "citation",
                "value": "BrainGlobe et. al., 2025., https://doi.org",
            },
            True,
            None,
            id="citation (multiple commas)",
        ),
        pytest.param(
            {
                "key": "resolution",
                "value": [1, 1],
            },
            True,
            None,
            id="2D resolution [1, 1]",
        ),
        pytest.param(
            {
                "key": "resolution",
                "value": (1, 1),
            },
            "AssertionError",
            "resolution should be of type list, but got tuple.",
            id="wrong resolution type (tuple)",
        ),
    ],
)
def test_validate_metadata(atlas, metadata, expected_output, error_message):
    """Check whether atlas metadata is validated correctly.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    metadata : dict
        A dictionary containing the metadata key and value to test.
    expected_output : bool or str
        True if the validation should pass, "AssertionError" if it should
        raise an error.
    error_message : str, optional
        The expected error message if validation fails, by default None.
    """
    atlas.metadata[metadata["key"]] = metadata["value"]
    if expected_output == "AssertionError":
        with pytest.raises(AssertionError, match=error_message):
            validate_metadata(atlas)
    else:
        assert validate_metadata(atlas) == expected_output


def test_validate_nested_metadata_structure_passes(atlas):
    """Verify `validate_nested_metadata_structure` passes for a valid atlas.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        A valid BrainGlobeAtlas instance.
    """
    assert validate_nested_metadata_structure(atlas)


@pytest.mark.parametrize(
    ["metadata_transform", "expected_error_message"],
    [
        pytest.param(
            lambda metadata: metadata.pop("coordinate_space"),
            r"atlas\.metadata is missing key: coordinate_space",
            id="missing top-level component",
        ),
        pytest.param(
            lambda metadata: metadata.update(
                {"terminology": ["not", "a", "dict"]}
            ),
            r"terminology should be a dict, but got list\.",
            id="component not a dict",
        ),
        pytest.param(
            lambda metadata: metadata["template"].pop("location"),
            r"template is missing key: location",
            id="missing location key",
        ),
        pytest.param(
            lambda metadata: metadata["coordinate_space"].update(
                {"version": 3.0}
            ),
            r"coordinate_space\.version should be of type str, "
            r"but got float\.",
            id="key with non-str value",
        ),
        pytest.param(
            lambda metadata: metadata["annotation_set"].pop("terminology"),
            r"annotation_set is missing key: terminology",
            id="missing nested sub-dict in annotation_set",
        ),
        pytest.param(
            lambda metadata: metadata["annotation_set"]["template"].update(
                {"version": "9.9"}
            ),
            r"annotation_set\.template \(.*'version': '9\.9'.*\) "
            r"does not match template \(",
            id="annotation_set template version mismatch",
        ),
        pytest.param(
            lambda metadata: metadata["annotation_set"]["terminology"].update(
                {"name": "different-terminology"}
            ),
            r"annotation_set\.terminology \(.*'name': "
            r"'different-terminology'.*\) does not match terminology \(",
            id="annotation_set terminology name mismatch",
        ),
    ],
)
def test_validate_nested_metadata_structure_negative(
    atlas, metadata_transform, expected_error_message
):
    """Verify `validate_nested_metadata_structure` fails with a message
    identifying the failing key for various malformed metadata structures.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    metadata_transform : callable
        Function that mutates a deep copy of `atlas.metadata` in place
        to introduce a specific structural fault.
    expected_error_message : str
        Regex matching the expected AssertionError message.
    """
    mutated_metadata = copy.deepcopy(atlas.metadata)
    metadata_transform(mutated_metadata)
    atlas.metadata = mutated_metadata

    with pytest.raises(AssertionError, match=expected_error_message):
        validate_nested_metadata_structure(atlas)


@pytest.mark.parametrize(
    ["metadata", "expected_type_name"],
    [
        pytest.param(None, "NoneType", id="metadata is None"),
        pytest.param(
            ["template", "annotation_set", "terminology", "coordinate_space"],
            "list",
            id="metadata is a list of the expected key names",
        ),
        pytest.param(
            "template annotation_set terminology coordinate_space",
            "str",
            id="metadata is a string containing the expected key names",
        ),
    ],
)
def test_validate_nested_metadata_structure_non_dict_metadata(
    atlas, metadata, expected_type_name
):
    """Verify `validate_nested_metadata_structure` fails with a message
    naming the actual type when `atlas.metadata` is not a dict.

    The list and string cases both contain the expected key names, so a
    plain membership test would wrongly report them as present.

    Parameters
    ----------
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    metadata : object
        A non-dict value to assign to `atlas.metadata`.
    expected_type_name : str
        The type name expected to appear in the AssertionError message.
    """
    atlas.metadata = metadata

    expected_error_message = re.escape(
        f"atlas.metadata should be a dict, but got {expected_type_name}."
    )
    with pytest.raises(AssertionError, match=expected_error_message):
        validate_nested_metadata_structure(atlas)


def test_validate_unique_acronyms_fail(mocker, atlas):
    """Check that an atlas with duplicate acronyms fails validation.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        Mocker fixture for patching.
    atlas : BrainGlobeAtlas
        A BrainGlobeAtlas instance.
    """
    # Create structures with duplicate acronyms
    structures_with_duplicates = {
        1: {"acronym": "root", "name": "Root"},
        2: {"acronym": "brain", "name": "Brain"},
        3: {"acronym": "brain", "name": "Brain Duplicate"},  # Duplicate!
        4: {"acronym": "cortex", "name": "Cortex"},
    }
    mocker.patch.object(atlas, "structures", structures_with_duplicates)

    with pytest.raises(AssertionError) as exc_info:
        validate_unique_acronyms(atlas)

    # Verify error contains the duplicate acronym and its name
    error_message = str(exc_info.value)
    assert "brain" in error_message
    assert "Brain Duplicate" in error_message


def _make_atlas_for_hierarchy_check(
    mocker,
    annotation: np.ndarray,
    structures_list: list[dict],
) -> BrainGlobeAtlas:
    """Create a lightweight BrainGlobeAtlas for hierarchy check tests."""
    atlas = object.__new__(BrainGlobeAtlas)
    mocker.patch.object(
        BrainGlobeAtlas,
        "annotation",
        new_callable=mocker.PropertyMock,
        return_value=annotation,
    )
    atlas.structures = StructuresDict(structures_list)
    return atlas


@pytest.mark.parametrize(
    "annotation",
    [
        pytest.param(
            np.array([0, 999, 101, 5, 1], dtype=np.uint32),
            id="all hierarchy ids with background",
        ),
        pytest.param(
            np.array([0, 1], dtype=np.uint32),
            id="subset of hierarchy ids",
        ),
        pytest.param(
            np.zeros((3, 3, 3), dtype=np.uint32),
            id="background only",
        ),
        pytest.param(
            np.array([], dtype=np.uint32),
            id="empty annotation",
        ),
    ],
)
def test_validate_annotation_regions_in_hierarchy_pass(
    mocker, structures, annotation
):
    """Verify valid annotations pass hierarchy validation."""
    atlas = _make_atlas_for_hierarchy_check(mocker, annotation, structures)
    assert validate_annotation_regions_in_hierarchy(atlas) is True


def test_validate_annotation_regions_in_hierarchy_registered():
    """Verify the hierarchy validation check is registered."""
    assert (
        validate_annotation_regions_in_hierarchy
        in get_all_validation_functions()
    )


def test_validate_annotation_regions_in_hierarchy_missing_ids(
    mocker, structures
):
    """Verify missing annotation IDs fail hierarchy validation."""
    annotation = np.array([0, 1, 42, 7, 42], dtype=np.uint32)
    atlas = _make_atlas_for_hierarchy_check(mocker, annotation, structures)

    with pytest.raises(AssertionError) as exc_info:
        validate_annotation_regions_in_hierarchy(atlas)

    error_message = str(exc_info.value)
    assert "[7, 42]" in error_message
    assert "not in the atlas hierarchy" in error_message


def test_validate_annotation_regions_in_hierarchy_disconnected_structure(
    mocker,
    structures,
):
    """Verify IDs for structures outside the hierarchy tree fail."""
    structures_with_orphan = copy.deepcopy(structures)
    structures_with_orphan.append(
        {
            "id": 777,
            "acronym": "orph",
            "name": "orphan",
            "rgb_triplet": [0, 0, 0],
            "structure_id_path": [888, 777],
        }
    )
    annotation = np.array([0, 1, 777], dtype=np.uint32)

    with pytest.warns(UserWarning, match="left out of the hierarchy"):
        atlas = _make_atlas_for_hierarchy_check(
            mocker, annotation, structures_with_orphan
        )

    with pytest.raises(AssertionError, match=r"\[777\]"):
        validate_annotation_regions_in_hierarchy(atlas)
