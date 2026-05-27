"""
Create churn targets using monthly customer snapshots.

A target is assigned as 1 if the customer places
a cease request within the next prediction window.

Each customer-month snapshot is treated as an
independent churn risk observation.
"""

import pandas as pd
import numpy as np


def create_target(
    customer_info,
    cease,
    prediction_window=30
):

    base_df = customer_info.copy()

    cease_target = cease[
        [
            "unique_customer_identifier",
            "cease_placed_date"
        ]
    ].copy()

    base_df = base_df.merge(
        cease_target,
        on="unique_customer_identifier",
        how="left"
    )

    base_df["days_to_cease"] = (
        base_df["cease_placed_date"]
        - base_df["datevalue"]
    ).dt.days

    base_df["target"] = np.where(
        (
            base_df["days_to_cease"] >= 0 # only consider cease requests placed after snapshot date
        )
        &
        (
            base_df["days_to_cease"]  
            <= prediction_window # only consider cease requests placed within prediction window
        ),
        1,
        0
    )

    # remove snapshots occurring after cease placement
    base_df = base_df[
        (
            base_df["days_to_cease"].isna() # keep if no cease placed
        )
        |
        (
            base_df["days_to_cease"] >= 0 # keep if snapshot before cease placement
        )
    ]

    base_df = (
        base_df
        .groupby(
            [
                "unique_customer_identifier",
                "datevalue"
            ],
            as_index=False
        )
        .agg({
            "target": "max",
            "days_to_cease": "min",
            "contract_status": "first",
            "contract_dd_cancels": "first",
            "dd_cancel_60_day": "first",
            "ooc_days": "first",
            "technology": "first",
            "speed": "first",
            "line_speed": "first",
            "sales_channel": "first",
            "crm_package_name": "first",
            "tenure_days": "first"
        })
    )

    return base_df

def audit_target(df):

    print("\nTarget Distribution")
    print(df["target"].value_counts())

    print("\nTarget Percentage")
    print(df["target"].value_counts(normalize=True))

    print("\nPositive Examples")

    print(
        df.loc[
            df["target"] == 1
        ].head()
    )