import pandas as pd

def create_submission(test_file, X_test, best_model, filename):
    """Generate and save a submission CSV."""

    y_pred_probs_test = best_model.predict_proba(X_test)[:, 1]

    submission = pd.DataFrame({
        "CustomerID": test_file["CustomerID"],
        "Churn": y_pred_probs_test
    })

    submission.to_csv(filename, index=False)

    print("Submission file created")