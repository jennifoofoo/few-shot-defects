import torch
import torch.nn.functional as F

from matching_variants import background, otsu, smooth, turned, variants


def scene(object_dir, extra_dir=None):
    """32 x 32 patches: background everywhere, an object in the middle, optionally something unknown in a corner."""
    f = torch.zeros(32, 32, 4)
    f[..., 0] = 1
    f[10:22, 10:22] = object_dir
    if extra_dir is not None:
        f[3:6, 3:6] = extra_dir
    return F.normalize(f + 0.01 * torch.rand(f.shape), dim=-1).view(1, 1024, 4)


OBJECT, UNKNOWN = torch.tensor([0.0, 1, 0, 0]), torch.tensor([0.0, 0, 1, 0])


def test_otsu_separates_two_groups():
    assert 0.2 < otsu(torch.cat([torch.full((50,), 0.1), torch.full((20,), 0.9)]).numpy()) < 0.9


def test_mask_keeps_object_and_unknown_things():
    bg = background(scene(OBJECT), scene(OBJECT, UNKNOWN))[0].view(32, 32)
    assert bg[0].all() and not bg[10:22, 10:22].any() and not bg[3:6, 3:6].any()


def test_smooth_keeps_constant_maps_and_prefers_areas():
    assert torch.allclose(smooth(torch.ones(1, 1024)), torch.ones(1, 1024))
    d = torch.zeros(32, 32)
    d[5, 5], d[20:23, 20:23] = 1.0, 0.8
    assert divmod(int(smooth(d.view(1, -1)).argmax()), 32) == (21, 21)


def test_rotated_references_never_raise_distances():
    ref, test = scene(OBJECT), scene(OBJECT, UNKNOWN)
    v = variants(ref, scene(UNKNOWN), test)
    assert len(v) == 8 and (v["rotate"] <= v["plain"]).all()
    assert v["plain"].max() > 0.5 > v["rotate"].max()


def test_turned():
    x = torch.rand(2, 3, 8, 8)
    t = turned(x)
    assert t.shape == (6, 3, 8, 8) and torch.equal(torch.rot90(t[4:], -3, (2, 3)), x)
