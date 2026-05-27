from src.load_data import load_data

from src.preprocessing import preprocess_data

from src.target_creation import create_target, audit_target

from src.feature_engineering import (
    create_call_features,
    create_usage_features,
    merge_features
)

from src.modelling import train_model

from src.eda import (
    plot_target_distribution,
    plot_monthly_churn_trend,
    plot_contract_status_vs_churn,
    plot_ooc_bucket_vs_churn,
    plot_dd_cancel_vs_churn,
    plot_loyalty_calls_vs_churn,
    # plot_hold_time_vs_churn
    plot_speed_gap_vs_churn,
    plot_technology_vs_churn,
    plot_sales_channel_vs_churn,
    plot_tenure_vs_churn,
    plot_usage_vs_churn,
    plot_top_cease_reasons
)

from src.business_output import (
    create_high_risk_customers,
    create_risk_segments
)

def main():

    # load
    cease, calls, customer_info, usage = load_data()

    # preprocess
    cease, calls, customer_info, usage = preprocess_data(
        cease,
        calls,
        customer_info,
        usage
    )

    # target creation
    base_df = create_target(
        customer_info,
        cease
    )
    # want to see a sample of the target creation output to check for correctness before proceeding with feature engineering
    audit_target(base_df)

    # features
    call_features = create_call_features(base_df, calls)
    usage_features = create_usage_features(base_df, usage)
    model_df = merge_features(base_df,call_features,usage_features)

    # eda
    plot_target_distribution(model_df)
    plot_monthly_churn_trend(model_df)
    plot_contract_status_vs_churn(model_df)
    plot_ooc_bucket_vs_churn(model_df)
    plot_dd_cancel_vs_churn(model_df)
    plot_loyalty_calls_vs_churn(model_df)
    plot_speed_gap_vs_churn(model_df)
    plot_technology_vs_churn(model_df)
    plot_sales_channel_vs_churn(model_df)
    plot_tenure_vs_churn(model_df)
    plot_usage_vs_churn(model_df)
    plot_top_cease_reasons(cease)


    # modeling

# --------------------------------------------------
# MODEL V1
# Full Feature Set
# --------------------------------------------------

    model_v1, results_df_v1, importance_df_v1 = train_model(model_df, model_name="v1_full_features")
    results_df_v1 = create_risk_segments(results_df_v1)
    high_risk_df_v1 = create_high_risk_customers(results_df_v1,top_n=100)

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

    model_df.to_csv("data/processed/model_df.csv",    index=False)
    results_df_v1.to_csv( "outputs/v1_predictions.csv",index=False)
    high_risk_df_v1.to_csv("outputs/v1_high_risk_customers.csv",index=False)
    importance_df_v1.to_csv("outputs/v1_feature_importance.csv",index=False)
    # --------------------------------------------------
    # MODEL V2
    # Reduced Behavioural Leakage Features
    # --------------------------------------------------

    leakage_cols = ["loyalty_calls","total_calls","avg_hold_time","avg_talk_time"]

    model_v2, results_df_v2, importance_df_v2 = train_model(model_df, model_name="v2_reduced_behavioural_features",additional_drop_columns=leakage_cols)
    results_df_v2 = create_risk_segments(results_df_v2)
    high_risk_df_v2 = create_high_risk_customers(results_df_v2,  top_n=100)

    # --------------------------------------------------
    # SAVE V2 OUTPUTS
    # --------------------------------------------------
    results_df_v2.to_csv( "outputs/v2_predictions.csv",index=False)
    high_risk_df_v2.to_csv("outputs/v2_high_risk_customers.csv",index=False)
    importance_df_v2.to_csv("outputs/v2_feature_importance.csv",index=False)

if __name__ == "__main__":
    main()