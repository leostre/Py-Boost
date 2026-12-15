from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42
N_SPLITS = 5


def make_folds(n_splits=N_SPLITS):
    params = dict(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return MultilabelStratifiedKFold(**params), StratifiedKFold(**params)


FOLDS, SKLEARN_FOLDS = make_folds()
