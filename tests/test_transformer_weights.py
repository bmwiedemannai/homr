import hashlib
import os
import tempfile
import unittest
from unittest import mock

from homr.main import download_weights
from homr.transformer import weights
from homr.transformer.configs import FilePaths


class TestTransformerWeights(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        weights._sha256.cache_clear()
        self.addCleanup(weights._sha256.cache_clear)
        shipped = FilePaths()
        self.registry = {}
        os.mkdir(os.path.join(self.folder.name, "t1"))
        for attribute in ("encoder_path", "decoder_path", "encoder_path_fp16", "decoder_path_fp16"):
            content = attribute.encode()
            name = os.path.basename(getattr(shipped, attribute))
            with open(os.path.join(self.folder.name, "t1", name), "wb") as f:
                f.write(content)
            self.registry[attribute] = hashlib.sha256(content).hexdigest()
        for patch in (
            mock.patch.object(weights, "FINETUNED_DIR", self.folder.name),
            mock.patch.dict(weights.TRANSFORMERS, {"t1": self.registry}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_default_keeps_the_shipped_weights(self) -> None:
        paths = FilePaths()
        weights.use(paths, weights.DEFAULT, False, False)
        self.assertEqual(vars(paths), vars(FilePaths()))

    def test_named_weights_are_used_and_checked(self) -> None:
        paths = FilePaths()
        weights.use(paths, "t1", False, False)
        folder = os.path.join(self.folder.name, "t1")
        self.assertEqual(os.path.dirname(paths.encoder_path), folder)
        self.assertEqual(os.path.dirname(paths.decoder_path_fp16), folder)
        self.assertEqual(paths.rhythmtokenizer, FilePaths().rhythmtokenizer)

    def test_other_file_is_refused(self) -> None:
        self.registry["decoder_path"] = "0" * 64
        with self.assertRaises(ValueError):
            weights.use(FilePaths(), "t1", False, False)
        # the GPU run loads only the fp16 files, which are right
        weights.use(FilePaths(), "t1", True, False)

    def test_missing_file_is_refused(self) -> None:
        paths = FilePaths()
        weights.use(paths, "t1", False, False)
        os.remove(paths.encoder_path_fp16)
        weights.use(FilePaths(), "t1", False, False)
        with self.assertRaises(FileNotFoundError):
            weights.use(FilePaths(), "t1", True, False)

    def test_unknown_name_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            weights.use(FilePaths(), "t2", False, False)

    def test_named_weights_are_not_downloaded(self) -> None:
        with (
            mock.patch("homr.main.os.path.exists", return_value=False),
            mock.patch("homr.main.download_utils.download_file") as download,
            mock.patch("homr.main.download_utils.unzip_file"),
        ):
            download_weights(False, False, False, "t1")
            self.assertEqual(download.call_count, 1)
            self.assertIn("segnet", download.call_args[0][0])
            download.reset_mock()
            download_weights(False, False, False)
            self.assertEqual(download.call_count, 3)


if __name__ == "__main__":
    unittest.main()
