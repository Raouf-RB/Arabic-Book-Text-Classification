import numpy as np
from scipy.sparse import load_npz
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score


print("Loading Training Data (34 books)...")
y_train = np.load("data/vectorized/y_train.npy")
X_train = load_npz("data/vectorized/X_train_hybrid.npz").tocsr()

best_svm = SVC(kernel='linear', C=10, random_state=42)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold = 1
accuracies = []

for train_index, val_index in cv.split(X_train, y_train):
    X_fold_train, X_fold_val = X_train[train_index], X_train[val_index]
    y_fold_train, y_fold_val = y_train[train_index], y_train[val_index]
    
    
    best_svm.fit(X_fold_train, y_fold_train)
    
    
    preds = best_svm.predict(X_fold_val)
    
    
    acc = accuracy_score(y_fold_val, preds)
    cm = confusion_matrix(y_fold_val, preds)
    accuracies.append(acc)
    
    
    print(f"\n--- Fold {fold} ---")
    print(f"Validation Set Size: {len(y_fold_val)} books")
    print(f"Accuracy: {acc * 100:.2f}%")
    print("Confusion Matrix:")
    print(f"                 Pred Econ  Pred Sci-Fi")
    print(f"Actual Econ            {cm[0][0]}            {cm[0][1]}")
    print(f"Actual Sci-Fi          {cm[1][0]}            {cm[1][1]}")
    
    fold += 1

print("\n" + "="*50)
print(f"Average CV Accuracy: {np.mean(accuracies) * 100:.2f}%")