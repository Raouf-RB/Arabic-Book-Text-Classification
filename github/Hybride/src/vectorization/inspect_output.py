import json
import numpy as np
from scipy.sparse import load_npz

# Set numpy to print small numbers nicely
np.set_printoptions(precision=3, suppress=True, linewidth=150)

print("=====================================================")
print("1. VIEWING THE LABELS (label_mapping.json)")
print("=====================================================")
with open("data/vectorized/label_mapping.json", "r", encoding="utf-8") as f:
    mapping = json.load(f)
print("Themes and their numeric IDs:", mapping)

y_train = np.load("data/vectorized/y_train.npy")
y_test = np.load("data/vectorized/y_test.npy")
print(f"First 10 labels in y_train: {y_train[:10]}")
print(f"First 10 labels in y_test:  {y_test[:10]}")

print("\n=====================================================")
print("2. VIEWING FASTTEXT MATRIX (X_train_fasttext.npy)")
print("=====================================================")
X_train_ft = np.load("data/vectorized/X_train_fasttext.npy")
print(f"Matrix Shape: {X_train_ft.shape} (Books x Vector Dimensions)")
print("\nHere is a snippet of the first book's 100-dimensional vector (first 15 numbers):")
print(X_train_ft[0, :15]) 
print("Notice how they are dense float numbers (e.g., -0.12, 0.45), representing semantic meaning.")

print("\n=====================================================")
print("3. VIEWING HYBRID MATRIX (X_train_hybrid.npz)")
print("=====================================================")
X_train_hybrid = load_npz("data/vectorized/X_train_hybrid.npz")


X_train_hybrid = X_train_hybrid.tocsr()

print(f"Matrix Shape: {X_train_hybrid.shape} (Books x [TF-IDF features + 100 FastText features])")
print("Because this matrix is mostly zeros (sparse), we show the non-zero features for the first book:")


first_book_features = X_train_hybrid[0].toarray()[0]

non_zero_indices = np.nonzero(first_book_features)[0]
non_zero_values = first_book_features[non_zero_indices]

print(f"Number of non-zero features in Book 1: {len(non_zero_indices)} out of {X_train_hybrid.shape[1]}")
print("\nFirst 10 active features (Index : Value):")
for idx, val in zip(non_zero_indices[:10], non_zero_values[:10]):
    if idx < 5000:
        print(f"  Column {idx} (TF-IDF word) : {val:.3f}")
    else:
        print(f"  Column {idx} (FastText dimension) : {val:.3f}")