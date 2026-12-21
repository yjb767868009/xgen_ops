"""Run directly with unittest, without Torch, CANN, or mapped devices."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xgen_ops import capabilities, target
sys.path.pop(0)


class FusionInstall(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.info = self.root / "ascend_ops_install.info"
        self.info.write_text("package_name=Ascend-cann-910b-ops\n")
        self.platform = self.root / "aarch64-linux/data/platform_config"
        self.platform.mkdir(parents=True)
        self.ini = self.platform / "profile.ini"
        self.config = "SoC_version=Ascend910B2\nShort_SoC_version=Ascend910B\nNpuArch=2201\n"
        self.ini.write_text(self.config)

    def test_numbered_devices_only(self):
        for name in ("davinci_manager", "davinci", "davinci2.bak", "davinci-1"):
            (self.root / name).touch()
        self.assertFalse(target.has_device_nodes(self.root))
        (self.root / "davinci11").touch()
        self.assertTrue(target.has_device_nodes(self.root))

    def test_offline_never_imports_backend(self):
        (self.platform.parents[1] / self.info.name).write_text(self.info.read_text().lower())
        with patch.dict(sys.modules, torch=None, torch_npu=None):
            self.assertEqual(target.select_target(self.root, False)[0], "Ascend910B2")

    def test_missing_or_conflicting_ops(self):
        self.info.unlink()
        with self.assertRaises(ValueError):
            target.select_target(self.root, False)
        self.info.write_text("package_name=Ascend-cann-910b-ops\n")
        (self.platform.parents[1] / self.info.name).write_text("package_name=Ascend-cann-910_93-ops\n")
        with self.assertRaises(ValueError):
            target.select_target(self.root, False)

    def test_validate_fields_not_filenames(self):
        self.ini.rename(self.platform / "Ascend910B2.ini")
        path = self.platform / "Ascend910B2.ini"
        for wrong in ("", self.config.replace("B2", "B"), self.config.replace("2201", "1001"),
                      self.config.replace("Short_SoC_version", "unrelated")):
            path.write_text(wrong)
            with self.assertRaises(ValueError):
                target.select_target(self.root, False)
        path.write_text(self.config.replace("2201", "DAV_2201"))
        self.assertEqual(target.select_target(self.root, False)[0], "Ascend910B2")
        self.ini.write_text(self.config.replace("2201", "1001"))
        with self.assertRaises(ValueError):
            target.select_target(self.root, False)

    def test_exact_skus(self):
        for suffix in ("1", "2", "2C", "3", "4", "4-1"):
            self.assertEqual(target.family("Ascend910B" + suffix), "ascend910b")
        self.assertEqual(target.family("Ascend910_9392"), "ascend910_93")
        for soc in ("Ascend910_9391", "Ascend910_9392X", "Ascend910_93", "Ascend910C"):
            with self.assertRaises(ValueError):
                target.family(soc)
        for invalid in ("", "Ascend910B", "Ascend910B20", "Ascend910B3X", "Ascend910_939", "Ascend950"):
            with self.assertRaises(ValueError):
                target.family(invalid)

    def test_9392_profile_and_ops(self):
        profile = "SoC_version=Ascend910_9392\nShort_SoC_version=Ascend910_93\nNpuArch=2201\n"
        self.info.write_text("package_name=Ascend-cann-910_93-ops\n")
        with patch.dict(sys.modules, torch=None, torch_npu=None):
            for bad in (self.config, profile.replace("_9392", "_9391"), profile.replace("2201", "1001"),
                        profile.replace("910_93\n", "910B\n")):
                self.ini.write_text(bad)
                with self.assertRaises(ValueError):
                    target.select_target(self.root, False)
            self.ini.write_text(profile)
            self.assertEqual(target.select_target(self.root, False)[0], "Ascend910_9392")
        torch = Mock()
        with patch.dict(sys.modules, torch=torch, torch_npu=Mock()):
            torch.npu.get_device_name.return_value = "Ascend910_9392"
            self.assertEqual(target.select_target(self.root, True)[0], "Ascend910_9392")
            torch.npu.get_device_name.return_value = "Ascend910_9391"
            with self.assertRaises(ValueError):
                target.select_target(self.root, True)

    def test_driver_error_propagates(self):
        with patch.dict(sys.modules, torch=Mock(), torch_npu=Mock()):
            sys.modules["torch"].npu.set_device.side_effect = RuntimeError("driver unavailable")
            with self.assertRaisesRegex(RuntimeError, "driver unavailable"):
                target.select_target(self.root, True)

    def test_online_uses_visible_device(self):
        self.ini.write_text(self.config.replace("B2", "B3"))
        torch = Mock()
        torch.npu.get_device_name.return_value = "Ascend910B3"
        with patch.dict(sys.modules, torch=torch, torch_npu=Mock()):
            self.assertEqual(target.select_target(self.root, True)[0], "Ascend910B3")
            torch.npu.set_device.assert_called_once_with(0)
            torch.npu.get_device_name.return_value = "Ascend910B2"
            with self.assertRaises(ValueError):
                target.select_target(self.root, True)

    def test_explicit_block_limit(self):
        for value, expected in (("", 40), ("3", 3), ("40", 40), ("garbage", 40), ("41", 40)):
            with patch.dict(os.environ, H3_NPU_VECTOR_BLOCKS=value):
                self.assertEqual(capabilities.get_vector_blocks(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
