import pandas as pd

def create_high_risk_customers(
    results_df,
    top_n=100
):

    """
    Create ranked customer list
    for retention prioritization.

    Customers with highest predicted
    churn probability are ranked first.
    """

    high_risk_df = results_df.sort_values("churn_probability",ascending=False).head(top_n)
    return high_risk_df


def create_risk_segments(
    results_df
):

    """
    Segment customers into
    actionable churn-risk groups.
    """

    results_df["risk_segment"] = pd.cut(
        results_df["churn_probability"],
        bins=[0, 0.30, 0.70, 1],
        labels=[
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ])

    return results_df