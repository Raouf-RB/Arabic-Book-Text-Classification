import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import confusion_matrix


print("Loading vectorized data...")
# Labels
y_train = np.load("data/vectorized/y_train.npy")
y_test = np.load("data/vectorized/y_test.npy")

# Hybrid Vectors
X_train_hybrid = load_npz("data/vectorized/X_train_hybrid.npz").tocsr()
X_test_hybrid = load_npz("data/vectorized/X_test_hybrid.npz").tocsr()


model_configs = {
    "SVM": {
        "model": SVC(random_state=42),
        "params": {"kernel": ["linear", "rbf"], "C": [0.1, 1, 10]}
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {"max_depth": [5, 10, 20, None], "min_samples_split": [2, 5, 10]}
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {"n_estimators": [100, 200, 300], "max_depth": [10, 20, None]}
    },
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]}
    },
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=42),
        "params": {"C": [0.1, 1, 10], "solver": ["lbfgs", "liblinear"]}
    }
}


def evaluate_cv_tuned(X_train, y_train, method_name):
    print(f"\n--- Tuning & 5x5 Cross Validation (Train Only): {method_name} ---")
    results = []
    best_models = {} 
    
    # Repeated K-Fold runs 5 folds, 5 times (25 evaluations total)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    
    for name, config in model_configs.items():
        print(f"  -> Tuning {name}...")
        
        # Set up Grid Search
        grid = GridSearchCV(config["model"], config["params"], cv=cv, scoring='f1_weighted', n_jobs=-1)
        grid.fit(X_train, y_train) # 
        
        # Get the best model
        best_model = grid.best_estimator_
        best_models[name] = best_model
        
        # Evaluate the best model
        scores = cross_validate(best_model, X_train, y_train, cv=cv, # <--- ONLY TRAINING DATA
                                scoring=['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted'])
        
        acc = np.mean(scores['test_accuracy'])
        prec = np.mean(scores['test_precision_weighted'])
        rec = np.mean(scores['test_recall_weighted'])
        f1 = np.mean(scores['test_f1_weighted'])
        
        print(f"     {name:20s} | Acc: {acc:.4f} | F1: {f1:.4f} | Best Params: {grid.best_params_}")
        
        results.append({
            "Method": method_name,
            "Classifier": name,
            "CV Accuracy": round(acc, 4),
            "CV Precision": round(prec, 4),
            "CV Recall": round(rec, 4),
            "CV F1-Score": round(f1, 4)
        })
        
    return results, best_models


def show_confusion_matrix(model, X_train, X_test, y_train, y_test, model_name):
    # Train on the full training set
    model.fit(X_train, y_train)
    # Predict on the completely unseen test set
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    
    print(f"\nConfusion Matrix for {model_name} (Test Set):")
    print(pd.DataFrame(cm, index=["Actual Economie", "Actual Sci-Fi"], 
                           columns=["Pred Economie", "Pred Sci-Fi"]))

if __name__ == "__main__":
    all_results = []
    
    results, best_models = evaluate_cv_tuned(X_train_hybrid, y_train, "Hybrid Tuned")
    all_results.extend(results)


    results_df = pd.DataFrame(all_results)
    print("\n" + "="*80)
    print("FINAL OPTIMIZED RESULTS (No Data Leakage)")
    print("="*80)
    print(results_df.to_markdown(index=False))
    
   
    print("\nEvaluating the best model on the untouched Test Set...")
    
    show_confusion_matrix(best_models["SVM"], X_train_hybrid, X_test_hybrid, y_train, y_test, "Hybrid SVM")