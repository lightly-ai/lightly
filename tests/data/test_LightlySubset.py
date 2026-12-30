import os
import random
import tempfile
from pathlib import Path
from typing import List, Tuple

import pytest
import torchvision
from PIL import Image as PILImageModule

from lightly.data.dataset import LightlyDataset
from lightly.data.lightly_subset import LightlySubset
from tests.data.test_LightlyDataset import TestLightlyDataset

try:
    import av
    import cv2

    from lightly.data._video import VIDEO_SUPPORT_AVAILABLE, VideoDataset

    VIDEO_DATASET_AVAILABLE = VIDEO_SUPPORT_AVAILABLE
except ModuleNotFoundError:
    VIDEO_DATASET_AVAILABLE = False


class TestLightlySubset(TestLightlyDataset):
    def setup_method(self) -> None:
        tmp_dir, folder_names, sample_names = self.create_dataset(
            n_subfolders=5, n_samples_per_subfolder=5
        )
        self.input_dir = tmp_dir

    def create_subset(self, seed=0) -> Tuple[LightlySubset, List[str]]:
        random.seed(seed)
        base_dataset = LightlyDataset(input_dir=self.input_dir)
        filenames_base_dataset = base_dataset.get_filenames()

        no_samples_subset = int(len(filenames_base_dataset) * 0.5)
        filenames_subset = random.sample(filenames_base_dataset, no_samples_subset)

        subset = LightlySubset(
            base_dataset=base_dataset, filenames_subset=filenames_subset
        )
        return subset, filenames_subset

    @pytest.mark.skipif(
        not VIDEO_DATASET_AVAILABLE,
        reason="torchvision<=0.25, PyAV, and CV2 are installed",
    )
    def create_video_subset(self, seed=0) -> Tuple[LightlySubset, List[str]]:
        random.seed(seed)
        self.create_video_dataset(n_videos=5, n_frames_per_video=10)
        base_dataset = LightlyDataset(self.input_dir)
        filenames_base_dataset = base_dataset.get_filenames()

        no_samples_subset = int(len(filenames_base_dataset) * 0.5)
        filenames_subset = random.sample(filenames_base_dataset, no_samples_subset)

        subset = LightlySubset(
            base_dataset=base_dataset, filenames_subset=filenames_subset
        )
        return subset, filenames_subset

    def test_create_lightly_subset(self):
        subset, filenames_subset = self.create_subset()

        assert subset.get_filenames() == filenames_subset
        for index_subset, filename_subset in enumerate(filenames_subset):
            sample, target, fname = subset.__getitem__(index_subset)
            assert filename_subset == fname

    @pytest.mark.skipif(
        not VIDEO_DATASET_AVAILABLE,
        reason="torchvision<=0.25, PyAV, and CV2 are installed",
    )
    def test_create_lightly_video_subset(self):
        subset, filenames_subset = self.create_video_subset()

        assert subset.get_filenames() == filenames_subset
        for index_subset, filename_subset in enumerate(filenames_subset):
            sample, target, fname = subset.__getitem__(index_subset)
            assert filename_subset == fname

    def test_lightly_subset_transform(self):
        subset, filenames_subset = self.create_subset()
        self.test_transform_setter(dataset=subset)

    def test_lightly_subset_dump(self):
        subset, filenames_subset = self.create_subset()
        dataset = subset

        out_dir = tempfile.mkdtemp()
        dataset.dump(out_dir)

        files_output_dir = LightlyDataset(input_dir=out_dir).get_filenames()
        assert set(files_output_dir) == set(dataset.get_filenames())

    def test_lightly_subset_dump__from_torch_dataset(self, tmp_path: Path) -> None:
        base_dataset = LightlyDataset.from_torch_dataset(
            torchvision.datasets.FakeData(size=12, image_size=(3, 8, 8))
        )
        subset = LightlySubset(
            base_dataset=base_dataset, filenames_subset=["5", "10", "2"]
        )

        subset.dump(output_dir=str(tmp_path / "all"))
        assert sorted(os.listdir(tmp_path / "all")) == ["10", "2", "5"]
        for index in [2, 5, 10]:
            with PILImageModule.open(tmp_path / "all" / str(index)) as image:
                assert image.tobytes() == base_dataset[index][0].tobytes()

        # "3" is in the base dataset but not in the subset.
        with pytest.warns(UserWarning, match="Skipping 1 filenames"):
            subset.dump(output_dir=str(tmp_path / "some"), filenames=["10", "3"])
        assert os.listdir(tmp_path / "some") == ["10"]
        with PILImageModule.open(tmp_path / "some" / "10") as image:
            assert image.tobytes() == base_dataset[10][0].tobytes()

    def test_lightly_subset_dump__caller_reorders_filenames(
        self, tmp_path: Path
    ) -> None:
        base_dataset = LightlyDataset.from_torch_dataset(
            torchvision.datasets.FakeData(size=12, image_size=(3, 8, 8))
        )
        filenames = ["5", "10", "2"]
        subset = LightlySubset(base_dataset=base_dataset, filenames_subset=filenames)
        filenames.reverse()
        # Reordering the returned list must not change the subset either.
        subset.get_filenames().sort()

        subset.dump(output_dir=str(tmp_path))
        assert sorted(os.listdir(tmp_path)) == ["10", "2", "5"]
        for index in [2, 5, 10]:
            with PILImageModule.open(tmp_path / str(index)) as image:
                assert image.tobytes() == base_dataset[index][0].tobytes()

    def test_lightly_subset_dump__custom_index_to_filename(
        self, tmp_path: Path
    ) -> None:
        # Like VideoDataset, this dataset has its own get_filenames(), which
        # does not know the custom filenames.
        class FakeDataWithFilenames(torchvision.datasets.FakeData):
            def get_filenames(self) -> List[str]:
                return [f"frame-{i}.png" for i in range(len(self))]

        base_dataset = LightlyDataset.from_torch_dataset(
            FakeDataWithFilenames(size=12, image_size=(3, 8, 8)),
            index_to_filename=lambda dataset, index: f"custom-{index}.png",
        )

        subset = LightlySubset(
            base_dataset=base_dataset, filenames_subset=["custom-0.png"]
        )
        subset.dump(output_dir=str(tmp_path / "first"))
        assert os.listdir(tmp_path / "first") == ["custom-0.png"]
        with PILImageModule.open(tmp_path / "first" / "custom-0.png") as image:
            assert image.tobytes() == base_dataset[0][0].tobytes()

        subset = LightlySubset(
            base_dataset=base_dataset,
            filenames_subset=["custom-7.png", "custom-3.png"],
        )
        subset.dump(output_dir=str(tmp_path / "all"))
        assert sorted(os.listdir(tmp_path / "all")) == ["custom-3.png", "custom-7.png"]
        for index in [3, 7]:
            filepath = tmp_path / "all" / f"custom-{index}.png"
            with PILImageModule.open(filepath) as image:
                assert image.tobytes() == base_dataset[index][0].tobytes()
