import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =====================================================
# 1️⃣ PREPROCESSING
# =====================================================

def preprocess_data(df):
    df = df.copy()
    df.fillna(df.mean(numeric_only=True), inplace=True)
    return df


# =====================================================
# 2️⃣ FEATURE ENGINEERING
# =====================================================

def create_features(df):
    df = df.copy()
    df["avg_previous"] = (df["G1"] + df["G2"]) / 2
    df["study_efficiency"] = df["avg_previous"] / (df["studytime"] + 1)
    df["high_absence"] = df["absences"].apply(lambda x: 1 if x > 10 else 0)
    return df


def performance_label(score):
    if score < 10:
        return 0
    elif score < 14:
        return 1
    elif score < 17:
        return 2
    else:
        return 3


# =====================================================
# 3️⃣ RECOMMENDATION SYSTEM
# =====================================================

def generate_recommendation(studytime, absences, avg_previous, prediction):
    recommendations = []

    if studytime < 2:
        recommendations.append("Increase daily study time.")

    if absences > 10:
        recommendations.append("Reduce absences to improve performance.")

    if avg_previous < 12:
        recommendations.append("Focus on strengthening core concepts.")

    if prediction == 3:
        recommendations.append("Maintain consistency and explore advanced topics.")

    return recommendations


# =====================================================
# 4️⃣ TRAIN MODEL
# =====================================================

def train_model(data_path="student_data.csv", model_path="model.pkl"):

    df = pd.read_csv(data_path)

    df = preprocess_data(df)
    df = create_features(df)
    df["performance"] = df["G3"].apply(performance_label)

    feature_cols = [
        "studytime",
        "absences",
        "G1",
        "G2",
        "avg_previous",
        "study_efficiency",
        "high_absence"
    ]

    X = df[feature_cols]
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

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print("✅ Model trained and saved successfully!")

    return model


# =====================================================
# 5️⃣ EVALUATE MODEL
# =====================================================

def evaluate_model(data_path="student_data.csv", model_path="model.pkl"):

    model = pickle.load(open(model_path, "rb"))

    df = pd.read_csv(data_path)

    df = preprocess_data(df)
    df = create_features(df)
    df["performance"] = df["G3"].apply(performance_label)

    feature_cols = [
        "studytime",
        "absences",
        "G1",
        "G2",
        "avg_previous",
        "study_efficiency",
        "high_absence"
    ]

    X = df[feature_cols]
    y = df["performance"]

    y_pred = model.predict(X)

    print("Accuracy:", accuracy_score(y, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y, y_pred))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y, y_pred))


# =====================================================
# RUN DIRECTLY (OPTIONAL)
# =====================================================

if __name__ == "__main__":
    train_model()
    evaluate_model()