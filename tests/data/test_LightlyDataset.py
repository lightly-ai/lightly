import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest
import torchvision
from PIL import Image as PILImageModule
from PIL.Image import Image
from torchvision.datasets.vision import StandardTransform, VisionDataset

from lightly.data import LightlyDataset
from lightly.data._utils import check_images
from lightly.transforms.torchvision_v2_compatibility import torchvision_transforms as T

try:
    import av
    import cv2

    from lightly.data._video import VIDEO_SUPPORT_AVAILABLE, VideoDataset

    VIDEO_DATASET_AVAILABLE = VIDEO_SUPPORT_AVAILABLE
except ModuleNotFoundError:
    VIDEO_DATASET_AVAILABLE = False


class TestLightlyDataset:
    def ensure_dir(self, path_to_folder: str):
        os.makedirs(path_to_folder, exist_ok=True)

    def create_dataset_no_subdir(self, n_samples: int) -> Tuple[str, List[str]]:
        dataset = torchvision.datasets.FakeData(size=n_samples, image_size=(3, 32, 32))

        tmp_dir = tempfile.mkdtemp()
        sample_names = [f"img_{i}.jpg" for i in range(n_samples)]
        for sample_idx in range(n_samples):
            data = dataset[sample_idx]
            path = os.path.join(tmp_dir, sample_names[sample_idx])
            data[0].save(path)
        return tmp_dir, sample_names

    def create_dataset(self, n_subfolders=5, n_samples_per_subfolder=20):
        n_tot = n_subfolders * n_samples_per_subfolder
        dataset = torchvision.datasets.FakeData(size=n_tot, image_size=(3, 32, 32))

        tmp_dir = tempfile.mkdtemp()

        folder_names = [f"folder_{i}" for i in range(n_subfolders)]
        sample_names = [f"img_{i}.jpg" for i in range(n_samples_per_subfolder)]

        for folder_idx in range(n_subfolders):
            for sample_idx in range(n_samples_per_subfolder):
                idx = (folder_idx * n_subfolders) + sample_idx
                data = dataset[idx]

                self.ensure_dir(os.path.join(tmp_dir, folder_names[folder_idx]))

                data[0].save(
                    os.path.join(
                        tmp_dir, folder_names[folder_idx], sample_names[sample_idx]
                    )
                )
        return tmp_dir, folder_names, sample_names

    def create_video_dataset(self, n_videos=5, n_frames_per_video=10, w=32, h=32, c=3):
        self.n_videos = n_videos
        self.n_frames_per_video = n_frames_per_video

        self.input_dir = tempfile.mkdtemp()
        self.ensure_dir(self.input_dir)
        self.frames = (np.random.randn(n_frames_per_video, w, h, c) * 255).astype(
            np.uint8
        )
        self.extensions = (".avi",)
        self.filenames = []

        for i in range(5):
            filename = f"output-{i}.avi"
            self.filenames.append(filename)
            path = os.path.join(self.input_dir, filename)
            out = cv2.VideoWriter(path, 0, 1, (w, h))
            for frame in self.frames:
                out.write(frame)
            out.release()

    def test_create_lightly_dataset_from_folder(self) -> None:
        n_subfolders = 5
        n_samples_per_subfolder = 10
        n_tot_files = n_subfolders * n_samples_per_subfolder

        dataset_dir, folder_names, sample_names = self.create_dataset(
            n_subfolders, n_samples_per_subfolder
        )

        dataset = LightlyDataset(input_dir=dataset_dir)
        filenames = dataset.get_filenames()

        fnames = []
        for dir_name in folder_names:
            for fname in sample_names:
                fnames.append(os.path.join(dir_name, fname))

        assert len(filenames) == n_tot_files
        assert len(dataset) == n_tot_files
        assert sorted(fnames) == sorted(filenames)

        out_dir = tempfile.mkdtemp()
        dataset.dump(out_dir)
        assert sum(
            len(os.listdir(os.path.join(out_dir, subdir)))
            for subdir in os.listdir(out_dir)
        ) == len(dataset)

        shutil.rmtree(dataset_dir)
        shutil.rmtree(out_dir)

    def test_create_lightly_dataset_from_folder_nosubdir(self) -> None:
        # create a dataset
        n_tot = 100
        tmp_dir, sample_names = self.create_dataset_no_subdir(n_tot)

        # create lightly dataset
        dataset = LightlyDataset(input_dir=tmp_dir)
        filenames = dataset.get_filenames()

        # tests
        assert len(filenames) == n_tot
        assert len(dataset) == n_tot
        assert sorted(sample_names) == sorted(filenames)

        for i in range(n_tot):
            sample, target, fname = dataset[i]

    def test_check_images(self) -> None:
        # create a dataset
        tmp_dir = tempfile.mkdtemp()
        n_healthy = 100
        n_corrupt = 20

        dataset = torchvision.datasets.FakeData(size=n_healthy, image_size=(3, 32, 32))
        sample_names = [f"img_{i}.jpg" for i in range(n_healthy)]
        for sample_name, data in zip(sample_names, dataset):
            path = os.path.join(tmp_dir, sample_name)
            data[0].save(path)

        corrupt_sample_names = [
            f"img_{i}.jpg" for i in range(n_healthy, n_healthy + n_corrupt)
        ]
        for sample_name in corrupt_sample_names:
            path = os.path.join(tmp_dir, sample_name)
            with open(path, "a") as f:
                f.write("this_is_not_an_image")

        # tests
        healthy_images, corrupt_images = check_images(tmp_dir)
        assert len(healthy_images) == n_healthy
        assert len(corrupt_images) == n_corrupt

    def test_not_existing_folder_dataset(self) -> None:
        with pytest.raises(ValueError):
            LightlyDataset("/a-random-hopefully-non/existing-path-to-nowhere/")

    def test_from_torch_dataset(self) -> None:
        _dataset = torchvision.datasets.FakeData(size=1, image_size=(3, 32, 32))
        dataset = LightlyDataset.from_torch_dataset(_dataset)
        assert len(_dataset) == len(dataset)
        assert len(dataset.get_filenames()) == len(dataset)

    def test_from_torch_dataset_with_transform(self) -> None:
        dataset_ = torchvision.datasets.FakeData(size=1, image_size=(3, 32, 32))
        dataset = LightlyDataset.from_torch_dataset(dataset_, transform=T.ToTensor())
        assert dataset.transform is not None
        assert dataset.dataset.transform is not None

    def test_transform_setter_updates_vision_dataset(self) -> None:
        """Update the image transform used by datasets reading self.transforms."""

        class PairedDataset(VisionDataset):
            def __getitem__(self, index: int) -> Tuple[int, int]:
                if self.transforms is None:
                    return index, index
                return self.transforms(index, index)

        source = PairedDataset(root="", target_transform=lambda y: y + 10)
        dataset = LightlyDataset.from_torch_dataset(source, transform=lambda x: x + 1)
        assert dataset[0] == (1, 10, "0")

        dataset.transform = lambda x: x + 2
        assert dataset[0] == (2, 10, "0")

        dataset.transform = None
        assert dataset[0] == (0, 10, "0")

    def test_transform_setter_preserves_joint_target(self) -> None:
        joint = StandardTransform(lambda x: x + 1, lambda y: y + 10)
        source = VisionDataset(root="", transforms=joint)
        dataset = LightlyDataset.from_torch_dataset(source)
        dataset.transform = lambda x: x + 2
        assert source.transforms(0, 0) == (2, 10)
        assert joint(0, 0) == (1, 10)

    def test_transform_setter_preserves_custom_joint_transform(self) -> None:
        class CustomTransform(StandardTransform):
            def __call__(self, x: int, y: int) -> Tuple[int, int]:
                return x + 8, y + 20

        joint = CustomTransform()
        source = VisionDataset(root="", transforms=joint)
        dataset = LightlyDataset.from_torch_dataset(source)
        dataset.transform = lambda x: x + 2
        assert source.transforms is joint

    def test_dump__from_torch_dataset_with_filenames(self, tmp_path: Path) -> None:
        dataset = LightlyDataset.from_torch_dataset(
            torchvision.datasets.FakeData(size=12, image_size=(3, 8, 8))
        )
        # "10" sorts before "2" but comes after it in the dataset.
        dataset.dump(output_dir=str(tmp_path), filenames=["2", "10"])

        assert sorted(os.listdir(tmp_path)) == ["10", "2"]
        for index in [2, 10]:
            with PILImageModule.open(tmp_path / str(index)) as image:
                assert image.tobytes() == dataset[index][0].tobytes()

    def test_dump__from_torch_dataset_with_unknown_filenames(
        self, tmp_path: Path
    ) -> None:
        dataset = LightlyDataset.from_torch_dataset(
            torchvision.datasets.FakeData(size=12, image_size=(3, 8, 8))
        )
        with pytest.warns(UserWarning, match="Skipping 1 filenames.*0_unknown"):
            dataset.dump(output_dir=str(tmp_path), filenames=["0_unknown", "3"])

        assert os.listdir(tmp_path) == ["3"]
        with PILImageModule.open(tmp_path / "3") as image:
            assert image.tobytes() == dataset[3][0].tobytes()

    def test_dump__from_folder_with_unknown_filenames(self, tmp_path: Path) -> None:
        input_dir, _ = self.create_dataset_no_subdir(n_samples=12)
        dataset = LightlyDataset(input_dir=input_dir)
        with pytest.warns(UserWarning, match="Skipping 1 filenames.*a_unknown.jpg"):
            dataset.dump(
                output_dir=str(tmp_path),
                filenames=["a_unknown.jpg", "img_2.jpg", "img_10.jpg"],
            )

        assert sorted(os.listdir(tmp_path)) == ["img_10.jpg", "img_2.jpg"]
        for filename in ["img_2.jpg", "img_10.jpg"]:
            expected = (Path(input_dir) / filename).read_bytes()
            assert (tmp_path / filename).read_bytes() == expected

    def test_filenames_dataset_no_samples(self) -> None:
        tmp_dir, folder_names, sample_names = self.create_dataset()
        with pytest.raises((RuntimeError, FileNotFoundError)):
            dataset = LightlyDataset(input_dir=tmp_dir, filenames=[])

    @pytest.mark.skip(reason="https://github.com/lightly-ai/lightly/issues/535")
    def test_filenames_dataset_with_subdir(self) -> None:
        tmp_dir, folder_names, sample_names = self.create_dataset()
        folder_name_to_target = {
            folder_name: i for i, folder_name in enumerate(folder_names)
        }
        all_filenames = [
            os.path.join(folder_name, sample_name)
            for folder_name in folder_names
            for sample_name in sample_names
        ]
        n_samples = int(len(all_filenames) / 2)
        for i in range(5):
            np.random.seed(i)
            filenames = np.random.choice(all_filenames, n_samples, replace=False)

            dataset = LightlyDataset(input_dir=tmp_dir, filenames=filenames)
            filenames_dataset = dataset.get_filenames()
            assert len(filenames_dataset) == len(dataset)
            assert len(filenames_dataset) == len(filenames)
            assert set(filenames_dataset) == set(filenames)
            filenames_dataset = set(filenames_dataset)
            for image, target, filename in dataset:
                assert isinstance(image, Image)
                folder_name = filename.split(sep=os.sep)[0]
                assert target == folder_name_to_target[folder_name]
                assert isinstance(filename, str)
                assert filename in filenames_dataset

    def test_filenames_dataset_no_subdir(self) -> None:
        # create a dataset
        n_tot = 100
        dataset = torchvision.datasets.FakeData(size=n_tot, image_size=(3, 32, 32))

        tmp_dir = tempfile.mkdtemp()
        all_filenames = [f"img_{i}.jpg" for i in range(n_tot)]
        for sample_idx in range(n_tot):
            data = dataset[sample_idx]
            path = os.path.join(tmp_dir, all_filenames[sample_idx])
            data[0].save(path)

        n_samples = len(all_filenames) // 2
        for i in range(5):
            np.random.seed(i)
            filenames = np.random.choice(all_filenames, n_samples, replace=False)

            dataset = LightlyDataset(input_dir=tmp_dir, filenames=filenames)
            filenames_dataset = dataset.get_filenames()
            assert len(filenames_dataset) == len(dataset)
            assert len(filenames_dataset) == len(filenames)
            assert set(filenames_dataset) == set(filenames)
            filenames_dataset = set(filenames_dataset)
            for image, target, filename in dataset:
                assert isinstance(image, Image)
                assert target == 0
                assert isinstance(filename, str)
                assert filename in filenames_dataset

    @pytest.mark.skipif(
        not VIDEO_DATASET_AVAILABLE,
        reason="torchvision<=0.25, PyAV, and CV2 are installed",
    )
    def test_video_dataset_available(self) -> None:
        self.create_video_dataset()
        dataset = LightlyDataset(input_dir=self.input_dir)

        out_dir = tempfile.mkdtemp()
        dataset.dump(out_dir, dataset.get_filenames()[(len(dataset) // 2) :])
        assert len(os.listdir(out_dir)) == len(dataset) // 2
        for filename in os.listdir(out_dir):
            assert filename in dataset.get_filenames()[(len(dataset) // 2) :]

    @pytest.mark.skipif(
        VIDEO_DATASET_AVAILABLE, reason="torchvision<=0.25, PyAV, and CV2 are installed"
    )
    def test_video_dataset_unavailable(self) -> None:
        tmp_dir = tempfile.mkdtemp()
        # simulate a video
        # the video dataset will check to see whether there exists a file
        # with a video extension, it's enough to fake a video file here
        path = os.path.join(tmp_dir, "my_file.png")
        dataset = torchvision.datasets.FakeData(size=1, image_size=(3, 32, 32))
        image, _ = dataset[0]
        image.save(path)
        os.rename(path, os.path.join(tmp_dir, "my_file.avi"))
        with pytest.raises(RuntimeError):
            dataset = LightlyDataset(input_dir=tmp_dir)

        shutil.rmtree(tmp_dir)
        return

    @pytest.mark.skipif(
        not VIDEO_DATASET_AVAILABLE,
        reason="torchvision<=0.25, PyAV, and CV2 are installed",
    )
    def test_video_dataset_filenames(self) -> None:
        self.create_video_dataset()
        all_filenames = self.filenames

        def filename_img_fits_video(filename_img: str):
            for filename_video in all_filenames:
                filename_video = filename_video[: -1 * len(".avi")]
                if filename_video in filename_img:
                    return True
            return False

        n_samples = int(len(all_filenames) / 2)
        np.random.seed(42)
        filenames = np.random.choice(all_filenames, n_samples, replace=False)

        dataset = LightlyDataset(input_dir=self.input_dir, filenames=filenames)

        filenames_dataset = dataset.get_filenames()
        for image, target, filename in dataset:
            assert isinstance(image, Image)
            assert filename_img_fits_video(filename)

            assert isinstance(filename, str)
            assert filename in filenames_dataset

    def test_transform_setter(self, dataset: Optional[LightlyDataset] = None) -> None:
        if dataset is None:
            tmp_dir, _, _ = self.create_dataset()
            dataset = LightlyDataset(input_dir=tmp_dir)
        # the transform of both datasets should be None
        assert dataset.transform is None
        assert dataset.dataset.transform is None
        # use the setter
        dataset.transform = T.ToTensor()
        # assert that the transform is set in the nested dataset
        assert dataset.transform is not None
        assert dataset.dataset.transform is not None

    def test_no_dir_no_transform_fails(self) -> None:
        with pytest.raises(ValueError):
            LightlyDataset(None, transform=T.ToTensor())

    @pytest.mark.skipif(
        not VIDEO_DATASET_AVAILABLE,
        reason="torchvision<=0.25, PyAV, and CV2 are installed",
    )
    def test_dataset_get_filenames(self) -> None:
        self.create_video_dataset()
        dataset = LightlyDataset(input_dir=self.input_dir)
        video_dataset = dataset.dataset

        # Get filenames using VideoDataset.get_filenames.
        video_dataset_filenames = video_dataset.get_filenames()

        # Get filenames using calls to VideoDataset.get_filename(index).
        # This removes the optimization introduced in VideoDatset.get_filenames.
        # Both methods should give the same result.
        get_filenames = VideoDataset.get_filenames
        del VideoDataset.get_filenames
        lightly_dataset_filenames = dataset.get_filenames()
        VideoDataset.get_filenames = get_filenames

        assert video_dataset_filenames == lightly_dataset_filenames

    def test_dataset_with_subdirs(self) -> None:
        tmp_dir, _, _ = self.create_dataset()

        # no read rights files
        for subdir, dirs, files in os.walk(tmp_dir):
            for filename in files:
                filepath = os.path.join(subdir, filename)
                os.chmod(filepath, 0o000)
        dataset = LightlyDataset(input_dir=tmp_dir)
        assert len(dataset.get_filenames()) > 0
        with pytest.raises(PermissionError):
            for _ in dataset:
                pass

        # no read rights subfolders
        for subdir, dirs, files in os.walk(tmp_dir):
            os.chmod(subdir, 0o000)
        with pytest.raises(PermissionError):
            dataset = LightlyDataset(input_dir=tmp_dir)

        # no read rights root
        os.chmod(tmp_dir, 0o000)
        with pytest.raises(PermissionError):
            dataset = LightlyDataset(input_dir=tmp_dir)

    def test_dataset_plain(self) -> None:
        tmp_dir, _ = self.create_dataset_no_subdir(100)

        # no read rights files
        for subdir, dirs, files in os.walk(tmp_dir):
            for filename in files:
                filepath = os.path.join(tmp_dir, filename)
                os.chmod(filepath, 0o000)
        dataset = LightlyDataset(input_dir=tmp_dir)
        assert len(dataset.get_filenames()) > 0
        with pytest.raises(PermissionError):
            for _ in dataset:
                pass

        # no read rights root
        os.chmod(tmp_dir, 0o000)
        with pytest.raises(PermissionError):
            dataset = LightlyDataset(input_dir=tmp_dir)
