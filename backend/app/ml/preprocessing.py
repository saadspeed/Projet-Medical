
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import clone


def main():

    # ==========================================
    # 1. Chargement du dataset
    # ==========================================

    root = Path(__file__).resolve().parents[3]

    cols = [
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal', 'num'
    ]

    df = pd.read_csv(
        root / 'data/raw/processed.cleveland.txt',
        header=None,
        na_values='?',
        skipinitialspace=True
    )

    assert df.shape[1] == 14

    df.columns = cols
    df = df.apply(pd.to_numeric, errors='raise')

    print("Dimensions initiales :", df.shape)
    print("Valeurs manquantes :")
    print(df.isna().sum())

    # ==========================================
    # 2. Validation et nettoyage des données
    # ==========================================

    domains = {
        'sex': [0, 1],
        'cp': [1, 2, 3, 4],
        'fbs': [0, 1],
        'restecg': [0, 1, 2],
        'exang': [0, 1],
        'slope': [1, 2, 3],
        'ca': [0, 1, 2, 3],
        'thal': [3, 6, 7],
        'num': [0, 1, 2, 3, 4]
    }

    for col, allowed in domains.items():
        invalid = df[col].notna() & ~df[col].isin(allowed)

        assert not invalid.any(), (
            f"Codes invalides dans {col}: "
            f"{df.loc[invalid, col].tolist()}"
        )

    assert not np.isinf(df.to_numpy()).any()

    assert df['num'].notna().all(), (
        "Cible manquante : examiner avant de poursuivre"
    )

    print("Doublons exacts :", df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True)

    for col in ['age', 'trestbps', 'chol', 'thalach']:
        assert (df[col].dropna() > 0).all(), (
            f"Valeur non positive : {col}"
        )

    print(df.describe().T)

    # ==========================================
    # 3. Séparation Train/Test
    # ==========================================

    X = df.drop(columns='num')

    y = df['num'].gt(0).astype(int).rename('target')

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    assert set(X_train.index).isdisjoint(X_test.index)

    print("Train :", X_train.shape)
    print("Test :", X_test.shape)

    print(pd.DataFrame({
        'train': y_train.value_counts(normalize=True),
        'test': y_test.value_counts(normalize=True)
    }))

    # ==========================================
    # 4. Construction du préprocesseur
    # ==========================================

    numeric = [
        'age', 'trestbps', 'chol',
        'thalach', 'oldpeak'
    ]

    categorical = [
        'sex', 'cp', 'fbs', 'restecg',
        'exang', 'slope', 'ca', 'thal'
    ]

    assert set(numeric + categorical) == set(X.columns)

    # Transformation des variables numériques

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Transformation des variables catégorielles

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ('numeric', num_pipe, numeric),
        ('categorical', cat_pipe, categorical)
    ])

    # ==========================================
    # 5. Ajustement et transformation
    # ==========================================

    # Ajustement uniquement sur le Train
    fitted = clone(preprocessor).fit(X_train)

    # Transformation du Train et du Test
    train_array = fitted.transform(X_train)
    test_array = fitted.transform(X_test)

    features = fitted.get_feature_names_out()

    print(
        "Dimensions transformées :",
        train_array.shape,
        test_array.shape
    )

    # Vérifications finales

    assert np.isfinite(train_array).all()
    assert np.isfinite(test_array).all()

    assert (
        train_array.shape[1]
        == test_array.shape[1]
        == len(features)
    )

    assert len(X_train) + len(X_test) == len(df)

    # ==========================================
    # 6. Sauvegarde des résultats
    # ==========================================

    processed = root / 'data/processed'
    models = root / 'models'

    processed.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    for name, x, target, arr in [
        ('train', X_train, y_train, train_array),
        ('test', X_test, y_test, test_array)
    ]:

        # Données avant transformation
        x.assign(target=target).to_csv(
            processed / f'cleveland_{name}.csv',
            index=False
        )

        # Données après transformation
        pd.DataFrame(
            arr,
            columns=features
        ).assign(
            target=target.to_numpy()
        ).to_csv(
            processed / f'cleveland_{name}_transformed.csv',
            index=False
        )

    # Préprocesseur non ajusté
    joblib.dump(
        preprocessor,
        models / 'preprocessor_template.joblib'
    )

    # Préprocesseur ajusté sur le Train
    joblib.dump(
        fitted,
        models / 'preprocessor_eda.joblib'
    )

    print("Prétraitement validé. Fichiers sauvegardés :")

    for p in sorted(processed.glob('cleveland_*.csv')):
        print(p.name)

    print(pd.DataFrame(train_array, columns=features).head())


if __name__ == "__main__":
    main()
