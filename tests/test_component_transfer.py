"""Remote-only algebra and input-isolation tests for the component comparison."""
import unittest

import numpy as np

from component_transfer import compose


class ComponentTransferTests(unittest.TestCase):
    def setUp(self):
        self.keys = [(128, 2), (128, 16), (8192, 2), (8192, 16)]
        self.small = np.array([4.0, 3.0, 2.5, 2.0])
        self.law = np.array([5.0, 4.0, 2.5, 1.5])

    def test_components_and_full_anchor(self):
        result = compose(self.small, self.law, 1.5, self.keys)
        np.testing.assert_array_equal(result, [3.5, 2.5, 2.5, 1.5])

    def test_small_quantization_is_unused(self):
        changed = self.small.copy()
        changed[[0, 2]] += 1000
        np.testing.assert_array_equal(compose(changed, self.law, 1.5, self.keys),
                                      compose(self.small, self.law, 1.5, self.keys))

    def test_baseline_shift_only_changes_absolute_loss(self):
        result = compose(self.small, self.law, 1.5, self.keys)
        np.testing.assert_array_equal(compose(self.small, self.law, 2.5, self.keys), result + 1)

    def test_common_small_model_offset_cancels(self):
        np.testing.assert_array_equal(compose(self.small + 16, self.law, 1.5, self.keys),
                                      compose(self.small, self.law, 1.5, self.keys))


if __name__ == "__main__":
    unittest.main()
