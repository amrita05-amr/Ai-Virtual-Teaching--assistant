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
