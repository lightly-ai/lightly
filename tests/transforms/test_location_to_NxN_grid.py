import torch

import lightly.transforms.random_crop_and_flip_with_grid as test_module


def test_location_to_NxN_grid() -> None:
    # create a test instance of the Location class
    test_location = test_module.Location(
        left=10,
        top=20,
        width=100,
        height=200,
        image_height=244,
        image_width=244,
        horizontal_flip=True,
        vertical_flip=False,
    )

    # create an instance of the class containing the function
    test_class = test_module.RandomResizedCropAndFlip(grid_size=3)

    # call the function with the test location
    result = test_class.location_to_NxN_grid(test_location)

    # create a tensor representing the expected cell centers inside
    # x in [10, 110] (flipped) and y in [20, 220]
    expected_output = torch.tensor(
        [
            [[93.3333, 53.3333], [60.0, 53.3333], [26.6667, 53.3333]],
            [[93.3333, 120.0], [60.0, 120.0], [26.6667, 120.0]],
            [[93.3333, 186.6667], [60.0, 186.6667], [26.6667, 186.6667]],
        ]
    )
    # check that the function output matches the expected output
    assert torch.allclose(result, expected_output)


def test_location_to_NxN_grid_in_bounds() -> None:
    location = test_module.Location(
        left=0,
        top=0,
        width=224,
        height=224,
        image_height=224,
        image_width=224,
        horizontal_flip=False,
        vertical_flip=True,
    )
    for grid_size in (1, 3, 7):
        transform = test_module.RandomResizedCropAndFlip(grid_size=grid_size)
        grid = transform.location_to_NxN_grid(location)
        assert grid.shape == (grid_size, grid_size, 2)
        assert torch.all(grid[..., 0] > location.left)
        assert torch.all(grid[..., 0] < location.left + location.width)
        assert torch.all(grid[..., 1] > location.top)
        assert torch.all(grid[..., 1] < location.top + location.height)
        # Vertical flip reverses y along rows (top row has largest y)
        if grid_size > 1:
            assert grid[0, 0, 1] > grid[-1, 0, 1]
