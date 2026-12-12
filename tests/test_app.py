"""Input validation and Streamlit integration for the dashboard."""

import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

import app
from infotheory import pipeline
from infotheory.awgn import simulate_awgn

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _image_bytes(image, format="PNG", **options):
    data = BytesIO()
    image.save(data, format=format, **options)
    return data.getvalue()


class UploadTests(unittest.TestCase):
    def test_utf8_bom_arabic_unicode_whitespace_and_line_endings(self):
        message = "\r\n  مرحبا e\u0301 😀\r\n "
        self.assertEqual(app.load_text(message.encode("utf-8-sig")), message)

    def test_invalid_utf8_is_rejected(self):
        with self.assertRaises(UnicodeDecodeError):
            app.load_text(b"\xffbroken")

    def test_text_size_boundary(self):
        text = "ع".encode("utf-8")
        self.assertEqual(app.load_text(text, max_bytes=len(text)), "ع")
        with self.assertRaisesRegex(app.UploadError, "size limit"):
            app.load_text(text, max_bytes=len(text) - 1)

    def test_png_is_loaded_as_rgb(self):
        data = _image_bytes(Image.new("L", (3, 2), 37))
        rgb = app.load_image(data)
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb, np.full((2, 3, 3), 37, np.uint8))

    def test_jpeg_exif_orientation_rotates_pixels(self):
        source = Image.new("RGB", (8, 12), "red")
        source.paste((0, 0, 255), (0, 6, 8, 12))
        exif = Image.Exif()
        exif[274] = 6
        rgb = app.load_image(_image_bytes(source, "JPEG", exif=exif, quality=100, subsampling=0))
        self.assertEqual(rgb.shape, (8, 12, 3))
        self.assertGreater(rgb[4, 1, 2], 230)
        self.assertGreater(rgb[4, -2, 0], 230)

    def test_transparent_and_partially_transparent_pixels_composite_over_white(self):
        image = Image.new("RGBA", (2, 1))
        image.putdata([(0, 0, 0, 0), (255, 0, 0, 128)])
        np.testing.assert_array_equal(app.load_image(_image_bytes(image)),
                                      [[[255, 255, 255], [255, 127, 127]]])

    def test_invalid_and_unsupported_images_are_rejected(self):
        for data in (b"invalid", _image_bytes(Image.new("RGB", (2, 2)), "GIF")):
            with self.subTest(prefix=data[:6]), self.assertRaisesRegex(app.UploadError, "PNG or JPEG"):
                app.load_image(data)

    def test_large_images_are_downscaled_instead_of_refused(self):
        data = _image_bytes(Image.new("RGB", (40, 30)))
        self.assertEqual(app.load_image(data, max_pixels=1200).shape, (30, 40, 3))
        scaled, note = app.load_image_with_note(data, max_pixels=300)
        self.assertLessEqual(scaled.shape[0] * scaled.shape[1], 300)
        self.assertEqual(scaled.shape[0] / scaled.shape[1], 30 / 40)
        self.assertIn("Downscaled from 40×30", note)

    def test_absurd_image_sizes_are_still_refused(self):
        data = _image_bytes(Image.new("RGB", (3, 4)))
        with patch.object(app, "MAX_UPLOAD_IMAGE_PIXELS", 11):
            with self.assertRaisesRegex(app.UploadError, "11 pixels"):
                app.load_image(data)

    def test_image_byte_limit_is_checked_before_open(self):
        data = _image_bytes(Image.new("RGB", (2, 2)))
        with patch.object(app.Image, "open") as open_image:
            with self.assertRaisesRegex(app.UploadError, "size limit"):
                app.load_image(data, max_bytes=len(data) - 1)
        open_image.assert_not_called()


class DashboardTests(unittest.TestCase):
    """The two tabs: each one owns its input form and shows only its own result."""

    def setUp(self):
        self.dashboard = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        self.assertFalse(self.dashboard.exception)

    def _widget(self, collection, key):
        return next(widget for widget in collection if widget.key == key)

    def _zero_noise(self, prefix="text"):
        self._widget(self.dashboard.checkbox, f"{prefix}_zero").check()

    def _submit(self, prefix="text"):
        self._widget(self.dashboard.button,
                     f"FormSubmitter:{prefix}_transmission-Run transmission").click()
        self.dashboard.run()
        self.assertFalse(self.dashboard.exception)

    def _choose_mode(self, mode):
        self._widget(self.dashboard.radio, "text_mode").set_value(mode)
        self.dashboard.run()
        self.assertFalse(self.dashboard.exception)

    def _diagnostic_limit(self, limit, prefix="text"):
        self._widget(self.dashboard.number_input, f"{prefix}_limit").set_value(limit)

    def _text_uploader(self):
        return next(widget for widget in self.dashboard.file_uploader
                    if widget.label == "UTF-8 text file")

    def _image_uploader(self):
        return next(widget for widget in self.dashboard.file_uploader
                    if widget.label == "PNG or JPEG image")

    def test_form_runs_pipeline_only_on_submission_and_keeps_actual_result(self):
        message = "مرحبا\n  e\u0301 😀 "
        with patch.object(pipeline, "transmit_text", wraps=pipeline.transmit_text) as transmit:
            self.dashboard.text_area[0].set_value(message).run()
            transmit.assert_not_called()
            self.dashboard.text_area[0].set_value(message)
            self._zero_noise()
            self._submit()
            transmit.assert_called_once()
        original, result = self.dashboard.session_state["simulation"]
        self.assertEqual(message, original)
        self.assertEqual(result.clean.output, message)
        self.assertEqual(result.direct.reception.output, message)
        self.assertEqual(result.coded.reception.output, message)
        self.assertFalse(self.dashboard.exception)

    def test_coding_scheme_selects_what_the_channel_carries(self):
        schemes = self._widget(self.dashboard.selectbox, "text_hamming")
        self.assertEqual(list(schemes.options), ["7,4", "8,4"])
        self._zero_noise()
        self._submit()
        seven = self.dashboard.session_state["simulation"][1]
        self.assertEqual(seven.hamming_mode, "7,4")
        self._widget(self.dashboard.selectbox, "text_hamming").set_value("8,4")
        self._submit()
        eight = self.dashboard.session_state["simulation"][1]
        self.assertEqual(eight.hamming_mode, "8,4")
        blocks = -(-eight.frame_bit_count // 4)     # four data bits per block, padded
        self.assertEqual(eight.coded.channel.transmitted_bit_count, 8 * blocks)
        self.assertNotEqual(seven.coded.channel.transmitted_bit_count,
                            eight.coded.channel.transmitted_bit_count)

    def test_long_output_offers_the_whole_text_as_a_download(self):
        message = "".join(f"line {index} of a message long enough to be cut short\n"
                          for index in range(200))
        self.assertGreater(len(message), 4096)
        self.dashboard.text_area[0].set_value(message)
        self._zero_noise()
        self._submit()
        captions = " ".join(caption.value for caption in self.dashboard.caption)
        self.assertIn("Showing the first 4,096 characters.", captions)
        downloads = self.dashboard.get("download_button")
        self.assertEqual([button.label for button in downloads], ["Download full text"] * 3)

    def test_utf8_upload_flows_through_pipeline_without_normalizing(self):
        self._choose_mode("UTF-8 file")
        message = "\r\n  مرحبا 😀\r\n "
        self._zero_noise()
        self._text_uploader().upload("message.txt", message.encode("utf-8-sig"), "text/plain")
        self._submit()
        original, result = self.dashboard.session_state["simulation"]
        self.assertEqual(original, message)
        self.assertEqual(result.coded.reception.output, message)

    def test_invalid_utf8_is_displayed_and_does_not_run_pipeline(self):
        self._choose_mode("UTF-8 file")
        self._text_uploader().upload("invalid.txt", b"\xff", "text/plain")
        with patch.object(pipeline, "transmit_text") as transmit:
            self._submit()
        transmit.assert_not_called()
        self.assertTrue(any("not valid UTF-8" in item.value for item in self.dashboard.warning))

    def test_image_upload_renders_three_reconstructions_and_block_selection(self):
        data = _image_bytes(Image.new("RGBA", (17, 9), (90, 50, 0, 128)))
        self._zero_noise("image")
        self._image_uploader().upload("sample.png", data, "image/png")
        self._submit("image")
        original, result = self.dashboard.session_state["simulation"]
        self.assertEqual(original.shape, (9, 17, 3))
        np.testing.assert_array_equal(result.clean.output, result.coded.reception.output)
        self.assertEqual(result.image_quality.clean_vs_direct[0], 0)
        self._widget(self.dashboard.selectbox, "image_block").set_value(3)
        self.dashboard.run()
        self.assertFalse(self.dashboard.exception)
        self.assertTrue(any("Discrete cosine transform" in item.value
                            for item in self.dashboard.subheader))

    def test_a_text_run_then_an_image_run_share_one_session(self):
        """Both tabs draw their reconstruction in one script run; the keys must not clash."""
        message = "".join(f"line {index} of a message long enough to be cut short\n"
                          for index in range(200))
        self.dashboard.text_area[0].set_value(message)
        self._zero_noise()
        self._submit()
        self.assertEqual(self.dashboard.session_state["simulation_mode"], "text")
        data = _image_bytes(Image.new("RGB", (17, 9), (90, 50, 0)))
        self._zero_noise("image")
        self._image_uploader().upload("sample.png", data, "image/png")
        self._submit("image")
        self.assertEqual(self.dashboard.session_state["simulation_mode"], "image")
        self.assertTrue(any("Reconstruction" in item.value
                            for item in self.dashboard.subheader))

    def test_invalid_image_upload_displays_error(self):
        self._image_uploader().upload("invalid.png", b"invalid", "image/png")
        with patch.object(pipeline, "transmit_image") as transmit:
            self._submit("image")
        transmit.assert_not_called()
        self.assertTrue(any("readable PNG or JPEG" in item.value for item in self.dashboard.warning))

    def test_damaged_direct_reception_is_shown_plainly(self):
        def inject(bits, eb_n0_db, **options):
            # Flip the first data bit of the first codeword: the direct receiver
            # keeps it, the Hamming receiver corrects it.
            samples = [0] * len(bits)
            samples[2] = -2 if bits[2] == "0" else 2
            return simulate_awgn(bits, eb_n0_db, noise_samples=samples, **options)

        self.dashboard.text_area[0].set_value("CRC example")
        self._diagnostic_limit(0)
        with patch.object(pipeline, "simulate_awgn", side_effect=inject):
            self._submit()
        _, result = self.dashboard.session_state["simulation"]
        self.assertEqual(result.coded.reception.output, "CRC example")
        self.assertIsNotNone(result.direct.reception.output)
        self.assertNotEqual(result.direct.reception.output, "CRC example")
        # The corrupted output is shown plainly; no warning or error box appears.
        self.assertFalse(self.dashboard.error)
        self.assertFalse(self.dashboard.warning)
        # The text tab ends with the reconstruction: the deferred diagnostics
        # section was removed from it, so the damaged text is the last thing shown.
        self.assertTrue(any("Recovered before correction" in element.value
                            for element in self.dashboard.markdown))
