import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from preprocessing import preprocess_data
from feature_engineering import create_features, performance_label


def train():

    df = pd.read_csv("../data/student_data.csv")

    df, _ = preprocess_data(df)
    df = create_features(df)

    df["performance"] = df["G3"].apply(performance_label)

    X = df.drop(["G3", "performance"], axis=1)
    y = df["performance"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    param_grid = {
        "n_estimators": [200, 300],
        "max_depth": [None, 10],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring="accuracy"
    )

    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    pickle.dump(model, open("../model/model.pkl", "wb"))

    print("Model trained and saved successfully!")

if __name__ == "__main__":
    train()
