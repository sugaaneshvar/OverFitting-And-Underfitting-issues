import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error
import pandas as pd

def demonstrate_regularization(X_train, X_test, y_train, y_test):
    """Compare different regularization techniques"""
    print("\n=== Regularization Techniques Comparison ===")
    
    # Create high-degree polynomial features (prone to overfitting)
    degree = 15
    poly = PolynomialFeatures(degree=degree)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    # Scale the features for better regularization performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_poly)
    X_test_scaled = scaler.transform(X_test_poly)
    
    # Define models to compare
    models = {
        'No Regularization': LinearRegression(),
        'L2 (Ridge) α=0.1': Ridge(alpha=0.1, random_state=42),
        'L2 (Ridge) α=1.0': Ridge(alpha=1.0, random_state=42),
        'L1 (Lasso) α=0.1': Lasso(alpha=0.1, random_state=42),
        'L1 (Lasso) α=1.0': Lasso(alpha=1.0, random_state=42),
        'Elastic Net α=0.1': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
    }
    
    results = []
    coefficients_info = []
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Model fits
    plt.subplot(2, 2, 1)
    X_plot = np.linspace(0, 4, 100).reshape(-1, 1)
    X_plot_poly = poly.transform(X_plot)
    X_plot_scaled = scaler.transform(X_plot_poly)
    
    # Plot true relationship and data
    plt.scatter(X_train, y_train, alpha=0.7, label='Training Data')
    plt.scatter(X_test, y_test, alpha=0.7, label='Test Data', color='red')
    plt.plot(X_plot, 0.5 * X_plot**3 - 2 * X_plot**2 + X_plot, 'k--', alpha=0.5, 
             label='True Relationship', linewidth=2)
    
    # Train and plot each model
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
        y_plot_pred = model.predict(X_plot_scaled)
        
        # Calculate errors
        train_error = mean_squared_error(y_train, y_train_pred)
        test_error = mean_squared_error(y_test, y_test_pred)
        
        results.append({
            'Model': name,
            'Train MSE': train_error,
            'Test MSE': test_error
        })
        
        # Store coefficient information
        if hasattr(model, 'coef_'):
            n_zero_coef = np.sum(np.abs(model.coef_) < 1e-6)
            coefficients_info.append({
                'Model': name,
                'Non-zero Coefficients': len(model.coef_) - n_zero_coef,
                'Max Coefficient': np.max(np.abs(model.coef_))
            })
        
        # Plot model fit
        plt.plot(X_plot, y_plot_pred, label=name, alpha=0.8)
    
    plt.title('Model Fits with Different Regularization Techniques')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Train vs Test errors
    plt.subplot(2, 2, 2)
    results_df = pd.DataFrame(results)
    x_pos = np.arange(len(results_df))
    
    bar_width = 0.35
    plt.bar(x_pos - bar_width/2, results_df['Train MSE'], bar_width, 
            label='Train MSE', alpha=0.7)
    plt.bar(x_pos + bar_width/2, results_df['Test MSE'], bar_width, 
            label='Test MSE', alpha=0.7)
    
    plt.xlabel('Models')
    plt.ylabel('Mean Squared Error')
    plt.title('Train vs Test MSE for Different Models')
    plt.xticks(x_pos, results_df['Model'], rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Coefficient magnitudes
    plt.subplot(2, 2, 3)
    for name, model in models.items():
        if hasattr(model, 'coef_'):
            plt.plot(np.abs(model.coef_), 'o-', alpha=0.7, label=name, markersize=3)
    
    plt.xlabel('Coefficient Index')
    plt.ylabel('Absolute Coefficient Value')
    plt.title('Coefficient Magnitudes (Log Scale)')
    plt.yscale('log')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Feature selection demonstration
    plt.subplot(2, 2, 4)
    coef_data = []
    for name, model in models.items():
        if hasattr(model, 'coef_'):
            n_non_zero = np.sum(np.abs(model.coef_) > 1e-6)
            coef_data.append({'Model': name, 'Non-zero Coefficients': n_non_zero})
    
    if coef_data:
        coef_df = pd.DataFrame(coef_data)
        plt.bar(coef_df['Model'], coef_df['Non-zero Coefficients'])
        plt.xlabel('Models')
        plt.ylabel('Number of Non-zero Coefficients')
        plt.title('Feature Selection: Non-zero Coefficients')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('regularization_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print results table
    print("\nModel Performance Comparison:")
    print("="*60)
    results_df = pd.DataFrame(results)
    print(results_df.round(4))
    
    if coefficients_info:
        print("\nCoefficient Analysis:")
        print("="*40)
        coef_df = pd.DataFrame(coefficients_info)
        print(coef_df)

def hyperparameter_tuning_demo():
    """Show the effect of different regularization strengths"""
    print("\n=== Regularization Strength Tuning ===")
    
    # Generate data
    X = np.linspace(0, 4, 100).reshape(-1, 1)
    y_true = 0.5 * X**3 - 2 * X**2 + X
    noise = np.random.normal(0, 1, 100).reshape(-1, 1)
    y = y_true + noise
    
    # High degree polynomial
    degree = 20
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    
    # Test different alpha values
    alphas = [0, 0.001, 0.01, 0.1, 1, 10, 100]
    
    plt.figure(figsize=(15, 5))
    
    # Ridge regularization
    plt.subplot(1, 2, 1)
    for alpha in alphas:
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(X_poly, y)
        y_pred = model.predict(X_poly)
        
        plt.plot(X, y_pred, label=f'α={alpha}', linewidth=2)
    
    plt.scatter(X, y, alpha=0.3, label='Data', color='black')
    plt.title('Ridge Regression: Effect of Regularization Strength (α)')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # Lasso regularization
    plt.subplot(1, 2, 2)
    for alpha in alphas:
        model = Lasso(alpha=alpha, random_state=42)
        model.fit(X_poly, y.ravel())
        y_pred = model.predict(X_poly)
        
        plt.plot(X, y_pred, label=f'α={alpha}', linewidth=2)
    
    plt.scatter(X, y, alpha=0.3, label='Data', color='black')
    plt.title('Lasso Regression: Effect of Regularization Strength (α)')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('regularization_strength.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # First run overfitting demo to get the data
    from overfitting_demo import demonstrate_overfitting
    X_train, X_test, y_train, y_test = demonstrate_overfitting()
    
    # Then run regularization demo
    demonstrate_regularization(X_train, X_test, y_train, y_test)
    hyperparameter_tuning_demo()