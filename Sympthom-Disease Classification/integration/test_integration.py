import unittest
import numpy as np
from integration import SyntheticClassifier, load_test


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = SyntheticClassifier()
        cls.X, cls.y = load_test()
        cls.row = cls.X.iloc[[0]].copy()

    def test_schema(self):
        self.assertEqual(self.clf.validate(self.X).shape, (10000, 498))
        self.assertEqual(set(self.y.unique()), set(self.clf.labels))

    def test_reordered_columns(self):
        a = self.clf.classify_prepared(self.row)
        b = self.clf.classify_prepared(self.row.iloc[:, ::-1])
        self.assertTrue(a.equals(b))

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            self.clf.validate(self.row.drop(columns='AGE'))

    def test_extra_column(self):
        with self.assertRaises(ValueError):
            self.clf.validate(self.row.assign(PATHOLOGY=0))

    def test_invalid_binary(self):
        row = self.row.copy()
        row.loc[row.index[0], 'SEX_M'] = 2
        with self.assertRaises(ValueError):
            self.clf.validate(row)

    def test_missing_value(self):
        row = self.row.copy()
        row.loc[row.index[0], 'AGE'] = np.nan
        with self.assertRaises(ValueError):
            self.clf.validate(row)

    def test_duplicate_columns(self):
        row = self.row.copy()
        names = list(row.columns)
        names[1] = names[0]
        row.columns = names
        with self.assertRaises(ValueError):
            self.clf.validate(row)

    def test_rank(self):
        rank = self.clf.rank_prepared(self.row, k=49)
        pred = self.clf.classify_prepared(self.row).iloc[0]
        self.assertEqual(int(rank.iloc[0].class_id), int(pred.predicted_id))
        self.assertAlmostEqual(rank.model_score.sum(), 1.0, places=7)
        self.assertTrue(rank.model_score.is_monotonic_decreasing)

    def test_all_predictions(self):
        pred = self.clf.classify_prepared(self.X).predicted_id.to_numpy()
        self.assertEqual(int((pred == self.y.to_numpy()).sum()), 9962)


if __name__ == '__main__':
    unittest.main(verbosity=2)
