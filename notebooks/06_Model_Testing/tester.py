def test_model(model, X_test):
    """
    Generate predictions using the trained model on test data.
    """

    predictions = model.predict(X_test)

    return predictions
