import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from mmb import depth_cache


@unittest.skipIf(torch is None, "requires the PyTorch runtime")
class TestDepthCache(unittest.TestCase):
    def check_layout(self, host, device):
        x = torch.randn(263, 4, 7, 11, generator=torch.Generator().manual_seed(7)).to(device)
        with tempfile.TemporaryDirectory() as tmp, patch.object(depth_cache, "reserve", return_value=1):
            if device == "cuda":
                before = torch.cuda.memory_allocated()
            cache = depth_cache.DepthCache(Path(tmp), (4,263,7,11), device, host=host)
            try:
                with self.assertRaisesRegex(ValueError, "invalid depth"):
                    cache.select(1)
                for chunk in x.split(8):
                    cache.append(chunk)
                cache.finish()
                files = Path(tmp).glob("slot*.f32")
                self.assertEqual(sum(p.stat().st_size for p in files), (3-host)*x[:,0].numel()*4)
                for d in [0,1,2,3,0,2,2,3,1,0]:
                    self.assertTrue(torch.equal(cache.select(d,chunk=17)[:,0], x[:,d]))
            finally:
                cache.close()
            self.assertIsNone(cache.active)
            if device == "cuda":
                torch.cuda.empty_cache()
                self.assertEqual(torch.cuda.memory_allocated(), before)

    def test_host_and_file(self):
        self.check_layout(1, "cpu")
        if torch.cuda.is_available():
            self.check_layout(1, "cuda")

    def test_file_only(self):
        self.check_layout(0, "cpu")
        if torch.cuda.is_available():
            self.check_layout(0, "cuda")

    def test_incomplete_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(depth_cache, "reserve", return_value=1):
            cache = depth_cache.DepthCache(Path(tmp), (4,5,7,11), "cpu", host=0)
            try:
                cache.append(torch.ones(3,4,7,11))
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    cache.finish()
                with self.assertRaisesRegex(ValueError, "outside cache"):
                    cache.append(torch.ones(3,4,7,11))
                cache.append(torch.ones(2,4,7,11))
                cache.finish()
                cache.slots[2].truncate(4)
                with self.assertRaisesRegex(OSError, "short scratch read"):
                    cache.select(2)
            finally:
                cache.close()


if __name__ == "__main__":
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("the in-job parity gate requires CUDA")
    unittest.main()
