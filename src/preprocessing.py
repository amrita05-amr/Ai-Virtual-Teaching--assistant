import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):
    df.fillna(df.mean(numeric_only=True), inplace=True)

    label_encoders = {}
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    return df, label_encoders
