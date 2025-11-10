import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def generate_sample_data():
    """Generate sample data with underlying polynomial relationship + noise"""
    n_samples = 50
    X = np.linspace(0, 4, n_samples)
    # True relationship: y = 0.5x^3 - 2x^2 + x + noise
    y_true = 0.5 * X**3 - 2 * X**2 + X
    noise = np.random.normal(0, 0.8, n_samples)
    y = y_true + noise
    
    return X.reshape(-1, 1), y, y_true

def demonstrate_overfitting():
    """Demonstrate overfitting with polynomial regression"""
    print("=== Overfitting Demonstration ===")
    
    X, y, y_true = generate_sample_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Try different polynomial degrees
    degrees = [1, 3, 15]
    train_errors = []
    test_errors = []
    
    plt.figure(figsize=(15, 5))
    
    for i, degree in enumerate(degrees):
        # Create polynomial features
        poly = PolynomialFeatures(degree=degree)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)
        
        # Fit linear regression
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train_poly)
        y_test_pred = model.predict(X_test_poly)
        
        # Calculate errors
        train_error = mean_squared_error(y_train, y_train_pred)
        test_error = mean_squared_error(y_test, y_test_pred)
        train_errors.append(train_error)
        test_errors.append(test_error)
        
        # Plot
        plt.subplot(1, 3, i+1)
        X_plot = np.linspace(0, 4, 100).reshape(-1, 1)
        X_plot_poly = poly.transform(X_plot)
        y_plot_pred = model.predict(X_plot_poly)
        
        plt.scatter(X_train, y_train, alpha=0.7, label='Training Data')
        plt.scatter(X_test, y_test, alpha=0.7, label='Test Data', color='red')
        plt.plot(X_plot, y_plot_pred, color='green', linewidth=2, label=f'Degree {degree} Fit')
        plt.plot(X_plot, 0.5 * X_plot**3 - 2 * X_plot**2 + X_plot, 'k--', alpha=0.5, label='True Relationship')
        
        plt.title(f'Polynomial Degree {degree}\nTrain MSE: {train_error:.3f}, Test MSE: {test_error:.3f}')
        plt.xlabel('X')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('overfitting_demonstration.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\nModel Performance Summary:")
    for i, degree in enumerate(degrees):
        print(f"Degree {degree}: Train MSE = {train_errors[i]:.4f}, Test MSE = {test_errors[i]:.4f}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = demonstrate_overfitting()