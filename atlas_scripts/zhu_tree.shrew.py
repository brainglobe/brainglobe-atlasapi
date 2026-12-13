"""Package the Chinese tree shrew brain atlas from Zhu et al. (2026)."""

from pathlib import Path

import pooch

__version__ = 0
ATLAS_NAME = "zhu_tree_shrew"
CITATION = "https://doi.org/10.1371/journal.pbio.3003773"
SPECIES = "Tupaia belangeri chinensis"
ATLAS_LINK = "http://www.treeshrewdb.org/MRI/"
ATLAS_PACKAGER = "Amirreza Bahramani"

# The NIfTI axes increase towards right, posterior, and superior.
ORIENTATION = "lai"
RESOLUTION = (50, 50, 75)
ROOT_ID = 9999

ARCHIVE_URL = f"{ATLAS_LINK}All_Data.tar"
DOWNLOAD_DIR_PATH = (
    Path.home() / "brainglobe_workingdir" / ATLAS_NAME / "downloads"
)

# Byte ranges for the full-size volumes and label table in the authors'
# uncompressed Treeshrew_atlas_build20260401 archive.
SOURCE_FILES = {
    "Brain_template.nii.gz": (
        "bytes=7168-58987034",
        "25a29158d80095376f9fcfb3fc8cb7265de1a76801b8c89a339aa1ac1d0a014c",
    ),
    "Brain_ROI.nii.gz": (
        "bytes=59937792-61352352",
        "56285ffb5838d87f99ab46ad3692d05239bf44017e845190b18c81f47944d472",
    ),
    "Brain_ROI.txt": (
        "bytes=5632-6490",
        "6f88ae99523d3010ab428d3063d59499251372fd5c1730aff984f54c574ce81a",
    ),
}


def download_resources():
    """Download the full-size MRI, detailed annotation, and label table."""
    for filename, (byte_range, sha256) in SOURCE_FILES.items():
        pooch.retrieve(
            url=ARCHIVE_URL,
            known_hash=sha256,
            path=DOWNLOAD_DIR_PATH,
            fname=filename,
            downloader=pooch.HTTPDownloader(
                headers={"Range": byte_range},
                progressbar=True,
                timeout=60,
            ),
        )


def retrieve_reference_and_annotation():
    """
    Retrieve the reference and annotation volumes.

    If possible, use brainglobe_utils.IO.image.load_any for opening images.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        A tuple containing the reference volume and the annotation volume.
    """
    reference = None
    annotation = None
    return reference, annotation


def retrieve_hemisphere_map():
    """
    Retrieve a hemisphere map for the atlas.

    Use a hemisphere map if the atlas is asymmetrical. This map is an array
    with the same shape as the template, where 1 marks the left hemisphere
    and 2 marks the right.

    Returns
    -------
    np.ndarray or None
        A numpy array representing the hemisphere map, or None if the atlas
        is symmetrical.
    """
    return None


def retrieve_structure_information():
    """
    Return a list of dictionaries with information about the atlas.

    Returns a list of dictionaries, where each dictionary represents a
    structure and contains its ID, name, acronym, hierarchical path,
    and RGB triplet.

    The expected format for each dictionary is:

    .. code-block:: python

        {
            "id": int,
            "name": str,
            "acronym": str,
            "structure_id_path": list[int],
            "rgb_triplet": list[int, int, int],
        }

    Returns
    -------
    list[dict]
        A list of dictionaries, each containing information for a single
        atlas structure.
    """
    return None


def retrieve_or_construct_meshes():
    """
    Return a dictionary mapping structure IDs to paths of mesh files.

    If the atlas is packaged with mesh files, download and use them. Otherwise,
    construct the meshes using available helper functions.

    Returns
    -------
    dict
        A dictionary where keys are structure IDs and values are paths to the
        corresponding mesh files.
    """
    meshes_dict = {}
    return meshes_dict


def retrieve_additional_references():
    """
    Return a dictionary of additional reference images.

    This function should be edited only if the atlas includes additional
    reference images. The dictionary should map the name of each additional
    reference image to its corresponding image stack data.

    Returns
    -------
    dict
        A dictionary mapping reference image names to their image stack data.
    """
    additional_references = {}
    return additional_references


if __name__ == "__main__":
    download_resources()
