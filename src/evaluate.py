import pickle
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocessing import preprocess_data
from feature_engineering import create_features, performance_label


def evaluate():

    model = pickle.load(open("../model/model.pkl", "rb"))
    df = pd.read_csv("../data/student_data.csv")

    df, _ = preprocess_data(df)
    df = create_features(df)
    df["performance"] = df["G3"].apply(performance_label)

    X = df.drop(["G3", "performance"], axis=1)
    y = df["performance"]

    y_pred = model.predict(X)

    print("Accuracy:", accuracy_score(y, y_pred))
    print(classification_report(y, y_pred))
    print(confusion_matrix(y, y_pred))


if __name__ == "__main__":
    evaluate()
