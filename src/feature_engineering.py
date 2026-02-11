def create_features(df):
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
