import pandas as pd


def preprocess_data(
    cease,
    calls,
    customer_info,
    usage
):

    # --------------------------------------------------
    # REMOVE DUPLICATES
    # --------------------------------------------------

    cease = cease.drop_duplicates()

    calls = calls.drop_duplicates()

    customer_info = customer_info.drop_duplicates()

    usage = usage.drop_duplicates()

    # --------------------------------------------------
    # DATE CONVERSIONS
    # --------------------------------------------------

    cease["cease_placed_date"] = pd.to_datetime(
        cease["cease_placed_date"]
    )

    cease["cease_completed_date"] = pd.to_datetime(
        cease["cease_completed_date"]
    )

    calls["event_date"] = pd.to_datetime(
        calls["event_date"]
    )

    customer_info["datevalue"] = pd.to_datetime(
        customer_info["datevalue"]
    )

    usage["calendar_date"] = pd.to_datetime(
        usage["calendar_date"]
    )

    # --------------------------------------------------
    # NUMERIC CONVERSIONS
    # --------------------------------------------------

    # customer_info numeric columns

    customer_numeric_cols = [
        "contract_dd_cancels",
        "dd_cancel_60_day",
        "ooc_days",
        "speed",
        "line_speed",
        "tenure_days"
    ]

    for col in customer_numeric_cols:

        customer_info[col] = pd.to_numeric(
            customer_info[col],
            errors="coerce"
        ).astype(float)

    # calls numeric columns

    calls_numeric_cols = [
        "talk_time_seconds",
        "hold_time_seconds"
    ]

    for col in calls_numeric_cols:

        calls[col] = pd.to_numeric(
            calls[col],
            errors="coerce"
        ).astype(float)

    # usage numeric columns

    usage_numeric_cols = [
        "usage_download_mbs",
        "usage_upload_mbs"
    ]

    for col in usage_numeric_cols:

        usage[col] = pd.to_numeric(
            usage[col],
            errors="coerce"
        ).astype(float)

    return cease, calls, customer_info, usage