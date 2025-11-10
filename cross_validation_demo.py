import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, validation_curve, learning_curve
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

def cross_validation_example():
    """Demonstrate cross-validation for regularization parameter tuning"""
    print("\n=== Cross-Validation for Regularization ===")
    
    # Generate sample data
    np.random.seed(42)
    X = np.linspace(0, 4, 100).reshape(-1, 1)
    y_true = 0.5 * X**3 - 2 * X**2 + X
    noise = np.random.normal(0, 1, 100).reshape(-1, 1)
    y = y_true + noise
    
    # Create pipeline with polynomial features and ridge regression
    model = make_pipeline(
        PolynomialFeatures(degree=15),
        StandardScaler(),
        Ridge()
    )
    
    # Test different alpha values
    param_range = np.logspace(-6, 3, 50)
    
    # Use validation curve to find optimal alpha
    train_scores, test_scores = validation_curve(
        model, X, y.ravel(), 
        param_name="ridge__alpha", 
        param_range=param_range,
        cv=5,  # 5-fold cross validation
        scoring="neg_mean_squared_error",
        n_jobs=-1
    )
    
    # Calculate mean and std
    train_scores_mean = -np.mean(train_scores, axis=1)
    train_scores_std = -np.std(train_scores, axis=1)
    test_scores_mean = -np.mean(test_scores, axis=1)
    test_scores_std = -np.std(test_scores, axis=1)
    
    # Find optimal alpha
    optimal_idx = np.argmin(test_scores_mean)
    optimal_alpha = param_range[optimal_idx]
    
    plt.figure(figsize=(12, 5))
    
    # Plot validation curve
    plt.subplot(1, 2, 1)
    plt.semilogx(param_range, train_scores_mean, label="Training score", color="darkorange", lw=2)
    plt.fill_between(param_range, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.2, color="darkorange")
    plt.semilogx(param_range, test_scores_mean, label="Cross-validation score", color="navy", lw=2)
    plt.fill_between(param_range, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.2, color="navy")
    
    plt.axvline(optimal_alpha, linestyle='--', color='red', label=f'Optimal α: {optimal_alpha:.2e}')
    plt.xlabel("Regularization Parameter (α)")
    plt.ylabel("Mean Squared Error")
    plt.title("Validation Curve for Ridge Regression")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    
    # Plot learning curves for different alphas
    plt.subplot(1, 2, 2)
    alphas = [0, 0.01, 1, 100]
    
    for alpha in alphas:
        model.set_params(ridge__alpha=alpha)
        train_sizes, train_scores, test_scores = learning_curve(
            model, X, y.ravel(), cv=5, 
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        train_scores_mean = -np.mean(train_scores, axis=1)
        test_scores_mean = -np.mean(test_scores, axis=1)
        
        plt.plot(train_sizes, test_scores_mean, 'o-', label=f'α={alpha}')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('Mean Squared Error')
    plt.title('Learning Curves for Different Regularization Strengths')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cross_validation_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Optimal regularization parameter (α): {optimal_alpha:.6f}")
    print(f"Best cross-validation MSE: {test_scores_mean[optimal_idx]:.4f}")

if __name__ == "__main__":
    cross_validation_example()