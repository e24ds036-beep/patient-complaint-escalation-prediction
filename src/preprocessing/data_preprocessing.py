
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from config.model_config import RANDOM_STATE, TEST_SIZE


def split_data(X, y):
    """
    Split features and target into training and testing datasets.

    Uses stratification to maintain the target class distribution.
    """

    if X.empty or y.empty:
        raise ValueError("Features or target data is empty.")

    if len(X) != len(y):
        raise ValueError(
            "Features and target must have equal number of rows."
        )

    if y.nunique() < 2:
        raise ValueError(
            "Target must contain at least two classes."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Train-test split completed.")
    print(f"Training features: {X_train.shape}")
    print(f"Testing features: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def build_preprocessor(X_train):
    """
    Build preprocessing transformations for numerical
    and categorical features.

    Numerical features:
        Missing value imputation + Standard Scaling.

    Categorical features:
        Missing value imputation + One-Hot Encoding.
    """

    if X_train.empty:
        raise ValueError("Training features are empty.")

    # Identify numerical and categorical columns
    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    transformers = []

    # Numerical preprocessing
    if numerical_columns:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]
        )

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    # Categorical preprocessing
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    print("Preprocessing transformations created.")
    print(f"Numerical features: {len(numerical_columns)}")
    print(f"Categorical features: {len(categorical_columns)}")

    return preprocessor
