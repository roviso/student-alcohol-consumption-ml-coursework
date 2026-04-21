import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

CATEGORICAL_COLS = ['school', 'sex', 'address', 'famsize', 'Pstatus',
                    'Mjob', 'Fjob', 'reason', 'guardian']
BINARY_COLS = ['schoolsup', 'famsup', 'paid', 'activities',
               'nursery', 'higher', 'internet', 'romantic']
NUMERIC_COLS = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime',
                'failures', 'famrel', 'freetime', 'goout',
                'Dalc', 'Walc', 'health', 'absences']
GRADE_COLS = ['G1', 'G2']


def load_and_prepare(path: str, drop_zero_g3: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    if drop_zero_g3:
        df = df[df['G3'] != 0].reset_index(drop=True)
    # Log-transform absences before any splitting
    df['absences'] = np.log1p(df['absences'])
    return df


def build_preprocessor(include_grades: bool = True) -> ColumnTransformer:
    numeric = NUMERIC_COLS + (GRADE_COLS if include_grades else [])
    return ColumnTransformer([
        ('num', StandardScaler(), numeric),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), CATEGORICAL_COLS),
        ('bin', OneHotEncoder(drop='first', sparse_output=False), BINARY_COLS),
    ], remainder='drop')
