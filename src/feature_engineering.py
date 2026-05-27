import pandas as pd



def create_call_features(
    base_df,
    calls,
    lookback_days=30
):

    """
    Create rolling historical call features.

    For each customer snapshot,
    only use calls BEFORE snapshot date.
    """

# attach customer call history
# to each customer snapshot

    calls_merged = base_df[
        [
            "unique_customer_identifier",
            "datevalue"
        ]
    ].merge(
        calls,
        on="unique_customer_identifier",
        how="left"
    )

# retain only calls occurring
# before the snapshot date

    calls_merged = calls_merged[
        (
            calls_merged["event_date"]
            < calls_merged["datevalue"]
        )
    ]

# THIS IS VERY IMPORTANT - RESTRICT TO RECENT BEHAVIOUR ONLY
# restrict features to recent
# behavioural history window
# e.g. only consider calls in the 30 days prior to snapshot
# this is to prevent data leakage and ensure features reflect recent behaviour
# without this, we may be using calls that occurred after the snapshot date, which would not be available in a real-world prediction scenario


    calls_merged["days_before_snapshot"] = (
        calls_merged["datevalue"]
        - calls_merged["event_date"]
    ).dt.days

    calls_merged = calls_merged[
        (
            calls_merged["days_before_snapshot"]
            <= lookback_days
        )
    ]

# summarize customer behaviour
# over historical 30-day period

    call_features = (
        calls_merged
        .groupby(
            [
                "unique_customer_identifier",
                "datevalue"
            ],
            as_index=False
        )
        .agg(
            total_calls=(
                "call_type",
                "count"
            ),
            # frequent contact may indicate
            # dissatisfaction or retention risk

            loyalty_calls=(
                "call_type",
                lambda x: (x == "Loyalty").sum()
            ),

            # loyalty/retention interactions
            # are strong churn indicators
            
            avg_talk_time=(
                "talk_time_seconds",
                "mean"
            ),

            avg_hold_time=(
                "hold_time_seconds",
                "mean"
            )
        )
    )

    return call_features


def create_usage_features(
    base_df,
    usage,
    lookback_days=30
):

    """
    Create broadband usage behaviour features
    using only historical activity occurring
    before each customer snapshot date.

    Recent usage patterns may capture
    customer engagement and service adoption.
     For each customer snapshot,"""

    usage_merged = base_df[
        [
            "unique_customer_identifier",
            "datevalue"
        ]
    ].merge(
        usage,
        on="unique_customer_identifier",
        how="left"
    )

    # retain only historical usage activity

    usage_merged = usage_merged[
        (
            usage_merged["calendar_date"]
            < usage_merged["datevalue"]
        )
    ]

    # rolling window

    usage_merged["days_before_snapshot"] = (
        usage_merged["datevalue"]
        - usage_merged["calendar_date"]
    ).dt.days

    usage_merged = usage_merged[
        (
            usage_merged["days_before_snapshot"]
            <= lookback_days
        )
    ]

# summarize recent customer
# contact-centre behaviour

    usage_features = (
        usage_merged
        .groupby(
            [
                "unique_customer_identifier",
                "datevalue"
            ],
            as_index=False
        )
        .agg(
            avg_download=(
                "usage_download_mbs",
                "mean"
            ),

            avg_upload=(
                "usage_upload_mbs",
                "mean"
            ),

            max_download=(
                "usage_download_mbs",
                "max"
            )
        )
    )

    return usage_features


def merge_features(
    base_df,
    call_features,
    usage_features
):


    """
    Combine customer snapshot data
    with temporally aligned behavioural features
    derived from calls and broadband usage.
    """

    df = base_df.merge(
        call_features,
        on=[
            "unique_customer_identifier",
            "datevalue"
        ],
        how="left"
    )

    df = df.merge(
        usage_features,
        on=[
            "unique_customer_identifier",
            "datevalue"
        ],
        how="left"
    )

 # service quality proxy:
# positive gap may indicate
# customers receiving lower-than-expected speeds

    df["speed_gap"] = (
        df["speed"]
        - df["line_speed"]
    )

    return df

def validate_features(df):

    print("\nMissing Values")
    print(df.isnull().mean().sort_values(ascending=False).head(10))

    print("\nFeature Summary")
    print(df.describe())

    print("\nSample Rows")
    print(df.head())