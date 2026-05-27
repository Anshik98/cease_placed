import pandas as pd
import duckdb


def load_data():

    cease = pd.read_csv(
        "data/raw/cease.csv"
    )

    calls = pd.read_csv(
        "data/raw/calls.csv"
    )

    customer_info = duckdb.query(
        """
        SELECT *
        FROM 'data/raw/customer_info.parquet'
        """
    ).to_df()

    usage = duckdb.query(
        """
        SELECT *
        FROM 'data/raw/usage.parquet'
        LIMIT 1000000
        """
    ).to_df()

    return cease, calls, customer_info, usage