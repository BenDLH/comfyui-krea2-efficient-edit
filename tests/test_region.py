import importlib.util
import pathlib

import torch

spec = importlib.util.spec_from_file_location("region", pathlib.Path(__file__).parents[1] / "region.py")
region = importlib.util.module_from_spec(spec)
spec.loader.exec_module(region)


def scene(height=768, width=1024, seed=0):
    torch.manual_seed(seed)
    base = torch.rand(1, 3, height // 32, width // 32)
    return torch.nn.functional.interpolate(base, size=(height, width), mode="bicubic").clamp(0, 1)


def with_square(source, y0, x0, size, colour=(0.9, 0.1, 0.1)):
    edited = source.clone()
    edited[:, :, y0:y0 + size, x0:x0 + size] = torch.tensor(colour).view(1, 3, 1, 1)
    return edited


def test_local_edit_gets_a_padded_box_on_the_grid():
    source = scene()
    core, box, scale = region.find_region(with_square(source, 300, 400, 120), source)
    x0, y0, x1, y1 = box
    assert scale == 1
    assert x0 <= 400 - 64 and y0 <= 300 - 64 and x1 >= 520 + 64 and y1 >= 420 + 64
    assert all(edge % region.BOX_GRID == 0 for edge in box)
    assert region.box_fraction(box, 768, 1024) < 0.3
    assert core[0, 0, 360, 460] and not core[0, 0, 20, 20]


def test_small_edit_box_has_the_minimum_side():
    source = scene()
    _, box, _ = region.find_region(with_square(source, 100, 100, 48), source)
    assert box[2] - box[0] >= region.BOX_MIN_SIDE and box[3] - box[1] >= region.BOX_MIN_SIDE


def test_no_change_finds_no_region():
    source = scene()
    _, box, _ = region.find_region(source.clone(), source)
    assert box is None


def test_global_change_covers_the_frame():
    source = scene()
    _, box, _ = region.find_region(scene(seed=1), source)
    assert region.box_fraction(box, 768, 1024) > region.GLOBAL_FRACTION


def test_large_frame_is_read_at_one_megapixel():
    source = scene(1536, 2048)
    core, box, scale = region.find_region(with_square(source, 600, 800, 240), source)
    assert scale == 2
    assert core.shape[-2:] == (1536, 2048)
    assert box[0] <= 800 and box[2] >= 1040 and box[2] <= 2048


def test_box_reaches_the_edge_of_a_frame_the_scale_does_not_divide():
    height, width = 2400, 3208  # read at a third; 3208 is not a multiple of 3
    source = scene(height, width)
    _, box, scale = region.find_region(with_square(source, height - 300, width - 300, 300), source)
    assert scale == 3
    assert box[2] == width and box[3] == height
    assert all(edge % 8 == 0 for edge in box)


def test_feather_is_solid_inside_and_open_at_the_picture_edge():
    alpha = region.feather([0, 256, 512, 768], 768, 1024, 1)
    assert alpha[0, 0, 500, 2] > 0.99
    assert alpha[0, 0, 500, 256] > 0.99
    assert alpha[0, 0, 500, 600] < 0.01
    assert alpha[0, 0, 200, 256] < 0.5


def test_tone_match_removes_drift_outside_the_edit():
    source = scene()
    crop = with_square(source, 200, 200, 100) + 0.05
    core = torch.zeros(1, 1, 768, 1024, dtype=torch.bool)
    core[:, :, 200:300, 200:300] = True
    matched = region.tone_matched(crop, source, core, 1)
    assert (matched - source)[:, :, 600:700, 800:900].abs().mean() < 0.01
    assert (matched - source)[:, :, 230:270, 230:270].abs().mean() > 0.2


def test_tone_match_with_an_edit_filling_most_of_the_crop():
    source = scene(800, 800)
    crop = with_square(source, 100, 100, 600) + 0.04
    core = torch.zeros(1, 1, 800, 800, dtype=torch.bool)
    core[:, :, 100:700, 100:700] = True
    matched = region.tone_matched(crop, source, core, 1)
    assert (matched - source)[:, :, :40, :].abs().mean() < 0.01
    assert (matched - source)[:, :, 300:500, 300:500].abs().mean() > 0.2


def test_shadow_beside_the_edit_does_not_tint_it():
    source = scene()
    crop = with_square(source, 200, 200, 100)
    crop[:, :, 300:360, 180:320] -= 0.08
    core = torch.zeros(1, 1, 768, 1024, dtype=torch.bool)
    core[:, :, 200:300, 200:300] = True
    matched = region.tone_matched(crop, source, core, 1)
    assert (matched - crop)[:, :, 230:270, 230:270].abs().max() < 0.01
