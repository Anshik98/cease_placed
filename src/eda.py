import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_style("whitegrid")

OUTPUT_PATH = "outputs/plots"

os.makedirs(
    OUTPUT_PATH,
    exist_ok=True
)


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def plot_churn_rate(
    df,
    group_col,
    title,
    xlabel,
    filename
):

    """
    Generic churn-rate plotting function.
    """

    churn_rates = (
        df
        .groupby(group_col)["target"]
        .mean()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        x=churn_rates.index,
        y=churn_rates.values
    )

    plt.title(title)

    plt.xlabel(xlabel)

    plt.ylabel("Churn Rate")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_PATH}/{filename}"
    )

     


# --------------------------------------------------
# TARGET DISTRIBUTION
# --------------------------------------------------

def plot_target_distribution(df):

    plt.figure(figsize=(6, 4))

    sns.countplot(
        data=df,
        x="target"
    )

    plt.title(
        "Customer Churn Target Distribution"
    )

    plt.xlabel("Target")

    plt.ylabel("Customer Snapshot Count")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_PATH}/target_distribution.png"
    )

     


# --------------------------------------------------
# MONTHLY CHURN TREND
# --------------------------------------------------

def plot_monthly_churn_trend(df):

    monthly_churn = (
        df
        .groupby("datevalue")["target"]
        .mean()
    )

    plt.figure(figsize=(12, 5))

    monthly_churn.plot()

    plt.title(
        "Monthly Churn Rate Trend"
    )

    plt.xlabel("Snapshot Date")

    plt.ylabel("Average Churn Rate")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_PATH}/monthly_churn_trend.png"
    )

     


# --------------------------------------------------
# CONTRACT STATUS
# --------------------------------------------------

def plot_contract_status_vs_churn(df):

    plot_churn_rate(
        df=df,
        group_col="contract_status",
        title="Churn Rate Across Contract Status Groups",
        xlabel="Contract Status",
        filename="contract_status_vs_churn.png"
    )


# --------------------------------------------------
# OOC DAYS BUCKET
# --------------------------------------------------

def plot_ooc_bucket_vs_churn(df):

    df = df.copy()

    df["ooc_bucket"] = pd.cut(
        df["ooc_days"],
        bins=[-99999, -90, -30, 0, 30, 90, 99999],
        labels=[
            "Deep In Contract",
            "Approaching Contract End",
            "Near Contract End",
            "Recently OOC",
            "Moderately OOC",
            "Long OOC"
        ]
    )

    plot_churn_rate(
        df=df,
        group_col="ooc_bucket",
        title="Churn Risk by Contract Lifecycle Stage",
        xlabel="Out-of-Contract Segment",
        filename="ooc_bucket_vs_churn.png"
    )


# --------------------------------------------------
# DD CANCEL BUCKET
# --------------------------------------------------

def plot_dd_cancel_vs_churn(df):

    df = df.copy()

    df["dd_cancel_bucket"] = pd.cut(
        df["dd_cancel_60_day"],
        bins=[-1, 0, 1, 3, 999],
        labels=[
            "No DD Cancels",
            "1 DD Cancel",
            "2-3 DD Cancels",
            "Frequent DD Cancels"
        ]
    )

    plot_churn_rate(
        df=df,
        group_col="dd_cancel_bucket",
        title="Churn Risk by Direct Debit Cancellation Behaviour",
        xlabel="DD Cancellation Segment",
        filename="dd_cancel_vs_churn.png"
    )


# --------------------------------------------------
# LOYALTY CALL BUCKET
# --------------------------------------------------

def plot_loyalty_calls_vs_churn(df):

    df = df.copy()

    df["loyalty_bucket"] = pd.cut(
        df["loyalty_calls"],
        bins=[-1, 0, 1, 3, 999],
        labels=[
            "No Loyalty Calls",
            "1 Loyalty Call",
            "2-3 Loyalty Calls",
            "Frequent Loyalty Calls"
        ]
    )

    plot_churn_rate(
        df=df,
        group_col="loyalty_bucket",
        title="Churn Risk by Retention-Team Interactions",
        xlabel="Loyalty Call Segment",
        filename="loyalty_calls_vs_churn.png"
    )


# --------------------------------------------------
# HOLD TIME EXPERIENCE
# --------------------------------------------------

# def plot_hold_time_vs_churn(df):

#     df = df.copy()

#     df["hold_time_bucket"] = pd.qcut(
#         df["avg_hold_time"],
#         q=4,
#         labels=[
#             "Low Hold Time",
#             "Medium Hold Time",
#             "High Hold Time",
#             "Very High Hold Time"
#         ]
#     )

#     plot_churn_rate(
#         df=df,
#         group_col="hold_time_bucket",
#         title="Churn Risk by Call-Centre Hold-Time Experience",
#         xlabel="Hold-Time Segment",
#         filename="hold_time_vs_churn.png"
#     )


# --------------------------------------------------
# SPEED GAP
# --------------------------------------------------

def plot_speed_gap_vs_churn(df):

    df = df.copy()

    df["speed_gap_bucket"] = pd.cut(
        df["speed_gap"],
        bins=[-99999, 0, 10, 30, 99999],
        labels=[
            "No Speed Gap",
            "Minor Speed Gap",
            "Moderate Speed Gap",
            "Severe Speed Gap"
        ]
    )

    plot_churn_rate(
        df=df,
        group_col="speed_gap_bucket",
        title="Churn Risk by Broadband Speed Underperformance",
        xlabel="Speed Gap Segment",
        filename="speed_gap_vs_churn.png"
    )


# --------------------------------------------------
# TECHNOLOGY
# --------------------------------------------------

def plot_technology_vs_churn(df):

    plot_churn_rate(
        df=df,
        group_col="technology",
        title="Churn Rate by Broadband Technology Type",
        xlabel="Technology Type",
        filename="technology_vs_churn.png"
    )


# --------------------------------------------------
# SALES CHANNEL
# --------------------------------------------------

def plot_sales_channel_vs_churn(df):

    plot_churn_rate(
        df=df,
        group_col="sales_channel",
        title="Churn Rate by Customer Acquisition Channel",
        xlabel="Sales Channel",
        filename="sales_channel_vs_churn.png"
    )


# --------------------------------------------------
# TENURE BUCKET
# --------------------------------------------------

def plot_tenure_vs_churn(df):

    df = df.copy()

    df["tenure_bucket"] = pd.cut(
        df["tenure_days"],
        bins=[0, 180, 365, 1095, 99999],
        labels=[
            "< 6 Months",
            "6-12 Months",
            "1-3 Years",
            "3+ Years"
        ]
    )

    plot_churn_rate(
        df=df,
        group_col="tenure_bucket",
        title="Churn Risk Across Customer Tenure Segments",
        xlabel="Tenure Segment",
        filename="tenure_vs_churn.png"
    )


# --------------------------------------------------
# USAGE SEGMENT
# --------------------------------------------------

def plot_usage_vs_churn(df):

    df = df.copy()

    df["usage_bucket"] = pd.qcut(
        df["avg_download"],
        q=4,
        labels=[
            "Low Usage",
            "Medium Usage",
            "High Usage",
            "Very High Usage"
        ]
    )

    plot_churn_rate(
        df=df,
        group_col="usage_bucket",
        title="Churn Risk by Broadband Usage Segment",
        xlabel="Download Usage Segment",
        filename="usage_vs_churn.png"
    )


# --------------------------------------------------
# CEASE REASONS
# --------------------------------------------------

def plot_top_cease_reasons(cease):

    top_reasons = (
        cease["reason_description_insight"]
        .value_counts()
        .head(10)
        .sort_values()
    )

    plt.figure(figsize=(12, 6))

    top_reasons.plot(
        kind="barh"
    )

    plt.title(
        "Most Common Customer Cease Reasons"
    )

    plt.xlabel("Count")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_PATH}/top_cease_reasons.png"
    )

     