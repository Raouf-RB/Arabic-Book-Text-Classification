import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score # k fold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'vectorization')))
from vectorizer import get_vectorized_data

def main():
    print("Lancement de l'évaluation (Avec K-Fold Cross-Validation)...")
    
    X_train, X_test, y_train, y_test = get_vectorized_data()

    if X_train is None:
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, '..', '..'))
    plots_dir = os.path.join(project_root, 'results', 'confusion_matrices_kfold')
    os.makedirs(plots_dir, exist_ok=True)

    models = {
        "SVM": SVC(kernel='linear', random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }

    print("\n" + "="*60)
    print("--- entrainement kfold et validation ---")
    print("="*60)

    results = {}
    classes = np.unique(y_train)

    for name, model in models.items():
        print(f"\n Modele : {name}")
        
        # validation croise su kfold
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"  - Moyenne K-Fold         : {cv_scores.mean() * 100:.2f}%")
        print(f"  - Écart-type             : {cv_scores.std() * 100:.2f}%")

        # 2. entrainement et test
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        results[name] = test_acc
        print(f"  - Précision sur le Test  : {test_acc * 100:.2f}%")
        
        # 3. MATRICE DE CONFUSION
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        
        fig, ax = plt.subplots(figsize=(6, 5))
        disp.plot(cmap=plt.cm.Blues, ax=ax)
        plt.title(f"Matrice de confusion (K-Fold) : {name}")
        plt.tight_layout()
        
        filename = name.replace(" ", "_").lower() + "_confusion.png"
        plt.savefig(os.path.join(plots_dir, filename))
        plt.close()

    
    
    print(f"\n Matrices sauvegardées dans : {plots_dir}")

if __name__ == "__main__":
    main()