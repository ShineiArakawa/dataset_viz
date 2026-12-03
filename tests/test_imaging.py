import io

import numpy as np
import PIL.Image
import pytest

import lib.imaging as imaging
from helpers import encode_image


def pil_size(data):
    with PIL.Image.open(io.BytesIO(data)) as im:
        return im.size


@pytest.mark.parametrize('fmt', ['PNG', 'JPEG', 'GIF', 'BMP', 'WEBP'])
@pytest.mark.parametrize('size', [(1, 1), (37, 211), (640, 480), (4000, 3)])
def test_probe_reads_size_from_the_first_bytes(fmt, size):
    data = encode_image(*size, fmt)
    assert pil_size(data) == size
    assert tuple(imaging.probe_image_size(data[:imaging.PROBE_BYTES])) == size


def test_probe_handles_webp_variants():
    rng = np.random.default_rng(0)
    rgb = PIL.Image.fromarray(rng.integers(0, 255, (45, 301, 3), dtype=np.uint8))
    rgba = PIL.Image.fromarray(rng.integers(0, 255, (45, 301, 4), dtype=np.uint8))
    variants = [(rgb, {}), (rgb, {'lossless': True}), (rgba, {}), (rgba, {'lossless': True}), (rgb, {'exif': b'Exif\0\0' + b'x' * 5000}),
                (rgb, {'save_all': True, 'append_images': [rgb, rgb], 'duration': 50})]
    kinds = set()
    for image, kwargs in variants:
        out = io.BytesIO()
        image.save(out, 'WEBP', **kwargs)
        data = out.getvalue()
        kinds.add(data[12:16])
        assert tuple(imaging.probe_image_size(data[:imaging.PROBE_BYTES])) == pil_size(data) == (301, 45), kwargs
    assert kinds == {b'VP8 ', b'VP8L', b'VP8X'}  # all three container layouts were exercised


def test_probe_handles_os2_bitmaps():
    """The oldest BMP header stores 16-bit sizes; reading it as the common one gives nonsense."""
    row = bytes(10 * 3) + bytes(2)  # 10 pixels of 24 bit, padded to a multiple of 4
    data = b'BM' + (26 + 6 * len(row)).to_bytes(4, 'little') + bytes(4) + (26).to_bytes(4, 'little')
    data += (12).to_bytes(4, 'little') + (10).to_bytes(2, 'little') + (6).to_bytes(2, 'little') + (1).to_bytes(2, 'little') + (24).to_bytes(2, 'little')
    data += row * 6
    assert pil_size(data) == (10, 6)
    assert tuple(imaging.probe_image_size(data)) == (10, 6)


def test_probe_handles_jpeg_variants():
    image = PIL.Image.fromarray(np.zeros((90, 160, 3), np.uint8))
    for kwargs in ({'progressive': True}, {'optimize': True}, {'quality': 30}):
        out = io.BytesIO()
        image.save(out, 'JPEG', **kwargs)
        assert tuple(imaging.probe_image_size(out.getvalue()[:imaging.PROBE_BYTES])) == (160, 90)

    gray = io.BytesIO()
    image.convert('L').save(gray, 'JPEG')
    assert tuple(imaging.probe_image_size(gray.getvalue())) == (160, 90)


def test_probe_gives_up_when_the_header_is_out_of_reach():
    """A big metadata segment in front of the frame header: the prefix is not enough, the whole file is."""
    image = PIL.Image.fromarray(np.zeros((90, 160, 3), np.uint8))
    out = io.BytesIO()
    image.save(out, 'JPEG', icc_profile=b'\x00' * 20_000)
    data = out.getvalue()
    assert imaging.probe_image_size(data[:imaging.PROBE_BYTES]) is None
    assert tuple(imaging.probe_image_size(data)) == (160, 90)
    assert tuple(imaging.image_size(data)) == (160, 90)


def test_other_formats_use_the_decoder():
    data = encode_image(33, 21, 'TIFF')
    assert imaging.probe_image_size(data[:imaging.PROBE_BYTES]) is None
    assert imaging.header_size(data[:imaging.PROBE_BYTES]) == (33, 21)  # the decoder only needs the header
    assert tuple(imaging.image_size(data)) == (33, 21)
    assert imaging.header_size(b'junk') is None


def test_only_image_decoders_ever_run():
    """Pillow chooses the decoder by content. A PostScript file called `x.png` must not reach Ghostscript,
    and neither may any other of the plugins that are not image formats of a dataset."""
    eps = b'%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 100 100\n%%EndComments\n0 0 moveto 100 100 lineto stroke\nshowpage\n'
    with PIL.Image.open(io.BytesIO(eps)) as im:  # without the restriction Pillow accepts it
        assert im.format == 'EPS'
    ppm = b'P6\n2 2\n255\n' + bytes(12)
    for data in (eps, ppm):
        assert imaging.header_size(data) is None
        for func in (imaging.image_size, imaging.decode_rgb, lambda d: imaging.downscale(d, 8)):
            with pytest.raises(PIL.UnidentifiedImageError):
                func(data)


@pytest.mark.parametrize('junk', [b'', b'\x89PNG', b'\xff\xd8', b'\xff\xd8\xff', b'GIF89a', b'BM', b'not an image at all', b'\xff\xd8' + b'\x00' * 50])
def test_probe_survives_junk(junk):
    assert imaging.probe_image_size(junk) is None
    with pytest.raises(Exception):
        imaging.image_size(junk)


def test_scaled_size():
    assert imaging.scaled_size(100, 50, 0) == (100, 50)  # 0: keep
    assert imaging.scaled_size(100, 50, 100) == (100, 50)
    assert imaging.scaled_size(100, 50, 200) == (100, 50)  # never upscales
    assert imaging.scaled_size(100, 50, 10) == (10, 5)
    assert imaging.scaled_size(50, 100, 10) == (5, 10)
    assert imaging.scaled_size(1000, 1, 10) == (10, 1)  # no side collapses to zero
    assert imaging.scaled_size(1999, 1333, 64) == (64, 43)


@pytest.mark.parametrize('fmt,mode', [('PNG', 'RGB'), ('PNG', 'L'), ('PNG', 'P'), ('PNG', 'RGBA'), ('PNG', '1'), ('JPEG', 'RGB'), ('JPEG', 'L'), ('WEBP', 'RGB'), ('GIF', 'P')])
@pytest.mark.parametrize('size', [(640, 480), (301, 997)])
def test_downscale_has_the_predicted_size(fmt, mode, size):
    data = encode_image(*size, fmt, mode)
    small = imaging.downscale(data, 64)
    assert pil_size(small) == imaging.scaled_size(*size, 64)
    assert tuple(imaging.probe_image_size(small)) == imaging.scaled_size(*size, 64)
    with PIL.Image.open(io.BytesIO(small)) as im:
        assert im.format == ('JPEG' if fmt == 'JPEG' else 'PNG')
    assert imaging.decode_rgb(small).shape == (*imaging.scaled_size(*size, 64)[::-1], 3)


def test_downscale_keeps_the_picture():
    """Compared with a plain box filter; a picture shifted by a single pixel would be off by about 12."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (10, 13, 3), dtype=np.uint8)
    image = PIL.Image.fromarray(base).resize((800, 600), PIL.Image.Resampling.BICUBIC)
    reference = np.asarray(image.resize((80, 60), PIL.Image.Resampling.BOX), np.float32)
    for fmt, tolerance in (('PNG', 1.5), ('JPEG', 3.5)):  # JPEG sources are compressed twice
        out = io.BytesIO()
        image.save(out, fmt)
        small = imaging.decode_rgb(imaging.downscale(out.getvalue(), 80)).astype(np.float32)
        assert np.abs(small - reference).mean() < tolerance, fmt


def test_gray_sources_are_sent_as_gray():
    """A thumbnail of a two-colour image must not become bigger than three gray channels would need."""
    rng = np.random.default_rng(0)
    dots = PIL.Image.fromarray((rng.random((362, 362)) > 0.8).astype(np.uint8) * 255).convert('P')
    out = io.BytesIO()
    dots.save(out, 'PNG')
    with PIL.Image.open(io.BytesIO(imaging.downscale(out.getvalue(), 128))) as im:
        assert im.mode == 'L'

    colour = PIL.Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).convert('P')
    out = io.BytesIO()
    colour.save(out, 'PNG')
    with PIL.Image.open(io.BytesIO(imaging.downscale(out.getvalue(), 32))) as im:
        assert im.mode == 'RGB'


@pytest.mark.parametrize('fmt,mode', [('PNG', 'RGB'), ('PNG', 'L'), ('PNG', 'P'), ('PNG', 'RGBA'), ('PNG', '1'), ('JPEG', 'RGB'), ('JPEG', 'CMYK'), ('GIF', 'P'), ('BMP', 'RGB'), ('WEBP', 'RGB'), ('TIFF', 'RGB')])
def test_decode_rgb(fmt, mode):
    data = encode_image(31, 17, fmt, mode)
    rgb = imaging.decode_rgb(data)
    assert rgb.shape == (17, 31, 3) and rgb.dtype == np.uint8
    assert rgb.flags.c_contiguous and not rgb.flags.writeable
    with PIL.Image.open(io.BytesIO(data)) as im:
        assert np.array_equal(rgb, np.asarray(im.convert('RGB')))


def test_decode_rejects_junk_and_bombs(monkeypatch):
    with pytest.raises(Exception):
        imaging.decode_rgb(b'junk')
    monkeypatch.setattr(PIL.Image, 'MAX_IMAGE_PIXELS', 1000)
    with pytest.raises(Exception):  # more than twice the limit is an error in PIL
        imaging.decode_rgb(encode_image(100, 100))


def test_deep_images_are_scaled_not_clipped():
    """16-bit and float images: Pillow's conversion would clip them to white."""
    ramp = np.linspace(0, 65535, 256 * 64).reshape(64, 256).astype(np.uint16)
    out = io.BytesIO()
    PIL.Image.fromarray(ramp).save(out, 'PNG')
    with PIL.Image.open(io.BytesIO(out.getvalue())) as im:
        assert im.mode.startswith('I')
    rgb = imaging.decode_rgb(out.getvalue())
    assert rgb.shape == (64, 256, 3) and np.array_equal(rgb[:, :, 0], (ramp >> 8).astype(np.uint8))
    assert np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 0], rgb[:, :, 2])
    small = imaging.decode_rgb(imaging.downscale(out.getvalue(), 64))
    assert small.shape == (16, 64, 3) and small[0, 0, 0] < 10 and small[-1, -1, 0] > 245  # still a ramp

    for values, expected in (
        (np.linspace(0.0, 1.0, 256, dtype=np.float32), np.arange(256)),  # the usual 0 .. 1 range
        (np.linspace(0.0, 0.5, 256, dtype=np.float32), np.rint(np.linspace(0.0, 0.5, 256) * 255)),  # not stretched
        (np.linspace(-3.0, 7.0, 256, dtype=np.float32), np.arange(256)),  # any other range: min .. max
    ):
        out = io.BytesIO()
        PIL.Image.fromarray(np.tile(values, (4, 1))).save(out, 'TIFF')
        got = imaging.decode_rgb(out.getvalue())[0, :, 0].astype(int)
        assert np.abs(got - expected).max() <= 1
