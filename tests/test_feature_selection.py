
import unittest
import pandas as pd

from config.config import SELECTED_FEATURES
from src.features.feature_selection import select_features

class TestFeatureSelection(unittest.TestCase):

    def test_selected_feature_count(self):
        sample_data = pd.DataFrame(
            [[0] * len(SELECTED_FEATURES)],
            columns=SELECTED_FEATURES
        )

        result = select_features(sample_data)

        self.assertEqual(result.shape[1], 21)
        self.assertEqual(list(result.columns), SELECTED_FEATURES)

if __name__ == "__main__":
    unittest.main()
