import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay
)


def train_model(df, model_name, additional_drop_columns=None):

    """
    Train churn prediction model using
    temporally ordered train/test split.

    Key modelling principles:
    - remove leakage-prone columns
    - preserve temporal ordering
    - handle missing values safely
    - encode categorical variables
    - use balanced logistic regression
      for churn imbalance
    """
    print("\nTRAINING MODEL:", model_name)

    # --------------------------------------------------
    # FEATURE SELECTION
    # --------------------------------------------------

    drop_cols = [
        "unique_customer_identifier", # not a predictive feature
        "target"   # target variable
    ] 
    if additional_drop_columns:
        drop_cols.extend(additional_drop_columns)
           
    X = df.drop(columns=drop_cols)
    y = df["target"]

    # --------------------------------------------------
    # TEMPORAL TRAIN / TEST SPLIT
    # --------------------------------------------------

    # train on older snapshots
    # test on newer snapshots
    unique_dates = df["datevalue"].drop_duplicates().sort_values()
    split_date = unique_dates.iloc[-2]


    X_train = X[X["datevalue"] < split_date].copy()
    X_test = X[X["datevalue"] >= split_date].copy()

    y_train = y.loc[X_train.index]
    y_test = y.loc[X_test.index]

    # remove raw date column after split
    X_train = X_train.drop(columns=["datevalue"])
    X_test = X_test.drop(columns=["datevalue"])

    print("\nTrain Shape:", X_train.shape)
    print("Test Shape:", X_test.shape)
    print(f"\nTrain Churn Rate: {y_train.mean():.2%}")
    print(f"Test Churn Rate: {y_test.mean():.2%}")

    # --------------------------------------------------
    # COLUMN TYPES
    # --------------------------------------------------

    categorical_cols = (X_train.select_dtypes(include="object").columns)
    numeric_cols = (X_train.select_dtypes(exclude="object").columns)

    # --------------------------------------------------
    # PREPROCESSING
    # --------------------------------------------------

    # median robust to outliers
    # scale numeric features so
    # logistic regression coefficients
    # become comparable 
    
    numeric_transformer = Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
    categorical_transformer = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("numeric",numeric_transformer,numeric_cols),("categorical",categorical_transformer,categorical_cols)])

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------

    model = Pipeline([("preprocessor",preprocessor),("classifier",LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))])

    # --------------------------------------------------
    # TRAINING
    # --------------------------------------------------

    model.fit(X_train,y_train)

    # --------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------

    preds = model.predict(X_test)

    probs = model.predict_proba(
        X_test
    )[:, 1]

    results_df = X_test.copy()
    results_df["actual_target"] = y_test.values
    results_df["predicted_target"] = preds
    results_df["churn_probability"] = probs
    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------


    print("\nMODEL PERFORMANCE SUMMARY")
    print("-" * 40)
    print(classification_report(y_test,preds))
    roc_auc = roc_auc_score(y_test,probs)
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Train Churn Rate: {y_train.mean():.2%}")
    print(f"Test Churn Rate: {y_test.mean():.2%}")
    # --------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------

    # extract transformed feature names
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    # extract logistic regression coefficients
    coefficients = model.named_steps["classifier"].coef_[0]

    # combine into dataframe
    importance_df = pd.DataFrame({"feature": feature_names,"coefficient": coefficients})

    print("\nTop Positive Churn Drivers\n")
    print(importance_df.sort_values("coefficient",ascending=False).head(10))

    print("\nTop Negative Churn Drivers\n")
    print(importance_df.sort_values("coefficient",ascending=True).head(10))

    # --------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------
    RocCurveDisplay.from_predictions(y_test,probs)  
    plt.title("ROC Curve for Churn Prediction Model")
    plt.tight_layout()
    plt.savefig(f"outputs/plots/{model_name}_roc_curve.png")

    # --------------------------------------------------
    # PRECISION-RECALL CURVE
    # --------------------------------------------------
    PrecisionRecallDisplay.from_predictions(y_test,probs)
    plt.title("Precision-Recall Tradeoff for Churn Prediction")
    plt.tight_layout()
    plt.savefig(f"outputs/plots/{model_name}_precision_recall_curve.png")
    
    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------
    ConfusionMatrixDisplay.from_predictions(y_test, preds)
    plt.title("Confusion Matrix for Churn Prediction")
    plt.tight_layout()
    plt.savefig(f"outputs/plots/{model_name}_confusion_matrix.png")

    return model, results_df, importance_df