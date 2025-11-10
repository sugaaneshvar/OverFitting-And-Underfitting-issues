"""
Overfitting and Regularization Demo
Foundations of Data Science Lab
"""

def main():
    print("Overfitting and Regularization Demonstration")
    print("=" * 50)
    
    # Run all demonstrations
    print("\n1. Demonstrating Overfitting...")
    from overfitting_demo import demonstrate_overfitting
    X_train, X_test, y_train, y_test = demonstrate_overfitting()
    
    print("\n2. Comparing Regularization Techniques...")
    from regularization_demo import demonstrate_regularization, hyperparameter_tuning_demo
    demonstrate_regularization(X_train, X_test, y_train, y_test)
    hyperparameter_tuning_demo()
    
    print("\n3. Cross-Validation for Parameter Tuning...")
    from cross_validation_demo import cross_validation_example
    cross_validation_example()
    
    print("\n" + "=" * 50)
    print("All demonstrations completed successfully!")
    print("Generated plots:")
    print("- overfitting_demonstration.png")
    print("- regularization_comparison.png")
    print("- regularization_strength.png")
    print("- cross_validation_results.png")

if __name__ == "__main__":
    main()