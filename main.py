
from pipeline import run_pipeline


def main():
    """
    Main entry point for the Patient Complaint
    Escalation Prediction project.
    """

    print("\n========================================")
    print(" PATIENT COMPLAINT ESCALATION PREDICTION")
    print("========================================")

    try:
        model, results = run_pipeline()

        print("\nFinal Model Results:")
        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

        print("\nProject execution completed successfully.")

    except Exception as error:
        print(f"\nPipeline execution failed: {error}")
        raise


if __name__ == "__main__":
    main()
