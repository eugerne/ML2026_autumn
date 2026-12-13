"""Educational DDXPlus demonstration on prepared synthetic test rows only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class SyntheticClassifier:
    def __init__(self, root=ROOT):
        root = Path(root)
        self.model = CatBoostClassifier().load_model(str(root / 'models/best_model_catboost.cbm'))
        self.schema = read_json(root / 'data/feature_schema.json')
        self.columns = self.schema['feature_columns']
        self.binary = self.schema['binary_columns']
        self.labels = {int(k): v for k, v in read_json(root / 'data/label_mapping.json').items()}
        self.classes = np.asarray(self.model.classes_, dtype=int)
        if len(self.columns) != 498 or len(set(self.columns)) != 498:
            raise ValueError('Expected 498 unique features')
        if self.columns != self.model.feature_names_:
            raise ValueError('Schema differs from model features')
        if len(self.classes) != 49 or set(self.classes) != set(self.labels):
            raise ValueError('Class mapping differs from model classes')
        if set(self.binary) != set(self.columns) - {'AGE', 'n_symptoms'}:
            raise ValueError('Incorrect binary schema')

    def validate(self, X):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError('Expected nonempty pandas DataFrame')
        if not X.columns.is_unique:
            raise ValueError('Duplicate feature names')
        missing = set(self.columns) - set(X.columns)
        extra = set(X.columns) - set(self.columns)
        if missing or extra:
            raise ValueError(f'Missing: {sorted(missing)}; unexpected: {sorted(extra)}')
        # Align by model feature names, not position of arbitrary incoming columns.
        X = X.loc[:, self.columns].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError('NaN or infinity in features')
        if not X[self.binary].isin([0, 1]).all().all():
            raise ValueError('Nonbinary evidence or SEX_M value')
        for c in ['AGE', 'n_symptoms']:
            if (X[c] < 0).any():
                raise ValueError(f'Negative {c}')
        if (X['n_symptoms'] % 1 != 0).any():
            raise ValueError('n_symptoms must be integer')
        # Preserve n_symptoms from the original prepared data. Do not assume it
        # equals the number of active encoded columns: rare discrepancies exist.
        return X

    def classify_prepared(self, X):
        X = self.validate(X)
        ids = np.asarray(self.model.predict(X)).reshape(-1).astype(int)
        return pd.DataFrame({'predicted_id': ids, 'predicted_class': [self.labels[i] for i in ids]}, index=X.index)

    def rank_prepared(self, X, k=3):
        X = self.validate(X)
        if not 1 <= k <= len(self.classes):
            raise ValueError('Invalid k')
        scores = self.model.predict_proba(X)
        order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
        rows = []
        for i, row in enumerate(order):
            for rank, j in enumerate(row, 1):
                cid = int(self.classes[j])
                rows.append((X.index[i], rank, cid, self.labels[cid], float(scores[i,j])))
        return pd.DataFrame(rows, columns=['row_index','rank','class_id','class_name','model_score'])


def load_test(root=ROOT):
    root = Path(root)
    X = pd.read_csv(root / 'data/X_test.csv')
    y = pd.read_csv(root / 'data/y_test.csv')
    if list(y.columns) != ['PATHOLOGY'] or len(X) != len(y):
        raise ValueError('Mismatch between test features and labels')
    if y.PATHOLOGY.isna().any() or not y.PATHOLOGY.isin(range(49)).all():
        raise ValueError('Unknown class label')
    return X, y.PATHOLOGY.astype(int)
