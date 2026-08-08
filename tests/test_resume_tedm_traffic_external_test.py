import importlib.util
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "resume_tedm_traffic_external_test.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("resume_tedm_external", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExternalTrafficPartsTest(unittest.TestCase):
    def test_prepares_links_without_moving_canonical_parts(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            canonical = root / "canonical"
            external = root / "external"
            canonical.mkdir()
            for index in range(3):
                (canonical / f"part_{index:05d}.npz").write_bytes(bytes([index]))
            result = tool.prepare_external_parts(canonical, external, total=5)
            self.assertEqual(result["canonical_parts_indexed"], 3)
            self.assertEqual(result["first_missing_part"], 3)
            for index in range(3):
                link = external / f"part_{index:05d}.npz"
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(), canonical / link.name)
                self.assertTrue((canonical / link.name).is_file())

    def test_external_real_resume_parts_form_one_prefix(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            canonical = root / "canonical"
            external = root / "external"
            canonical.mkdir()
            for index in range(2):
                (canonical / f"part_{index:05d}.npz").write_bytes(b"c")
            tool.prepare_external_parts(canonical, external, total=4)
            (external / "part_00002.npz").write_bytes(b"e")
            result = tool.prepare_external_parts(canonical, external, total=4)
            self.assertEqual(result["external_completed_parts"], 3)
            self.assertEqual(result["first_missing_part"], 3)
            self.assertEqual(tool.physical_bytes(external), 1)

    def test_rejects_noncontiguous_canonical_prefix(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            canonical = Path(root) / "canonical"
            canonical.mkdir()
            (canonical / "part_00001.npz").write_bytes(b"x")
            with self.assertRaisesRegex(RuntimeError, "non-contiguous"):
                tool.prepare_external_parts(canonical, Path(root) / "external", total=3)

    def test_excludes_zero_byte_canonical_suffix_without_deleting_it(self):
        tool = load_tool()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            canonical = root / "canonical"
            external = root / "external"
            canonical.mkdir()
            (canonical / "part_00000.npz").write_bytes(b"valid")
            (canonical / "part_00001.npz").write_bytes(b"")
            result = tool.prepare_external_parts(canonical, external, total=3)
            self.assertEqual(result["canonical_parts_indexed"], 1)
            self.assertEqual(result["invalid_zero_byte_canonical_parts"], ["part_00001.npz"])
            self.assertFalse((external / "part_00001.npz").exists())
            self.assertTrue((canonical / "part_00001.npz").exists())


if __name__ == "__main__":
    unittest.main()
