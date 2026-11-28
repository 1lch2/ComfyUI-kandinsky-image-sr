import numpy as np
from PIL import Image

from kandinsky_image_sr.png import save_png


def test_parallel_png_round_trip(tmp_path):
    # Several slabs, including a partial final slab and wrapping row differences.
    pixels = np.random.default_rng(0).integers(0, 256, (1501, 1201, 3), dtype=np.uint8)
    path = tmp_path / "output.PNG"
    save_png(Image.fromarray(pixels), path)

    with Image.open(path) as output:
        output.verify()
    with Image.open(path) as output:
        assert output.mode == "RGB"
        np.testing.assert_array_equal(output, pixels)


def test_png_preserves_alpha(tmp_path):
    image = Image.new("RGBA", (1200, 1200), (30, 60, 90, 127))
    path = tmp_path / "output.png"
    save_png(image, path)

    with Image.open(path) as output:
        assert output.mode == "RGBA"
        assert output.getpixel((1199, 1199)) == (30, 60, 90, 127)
