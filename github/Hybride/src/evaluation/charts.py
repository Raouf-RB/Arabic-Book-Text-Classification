import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.size': 12})


cv_data = {
    'Model': ['SVM', 'Decision Tree', 'Random Forest', 'KNN', 'Logistic Regression'],
    'Accuracy': [0.8724, 0.8362, 0.9029, 0.8714, 0.8952],
    'Precision': [0.8992, 0.8721, 0.9141, 0.8961, 0.9114],
    'Recall': [0.8724, 0.8362, 0.9029, 0.8714, 0.8952],
    'F1-Score': [0.8680, 0.8330, 0.8999, 0.8683, 0.8936]
}

df_cv = pd.DataFrame(cv_data)
df_cv.set_index('Model', inplace=True)


print("Generating Validation Set Bar Chart...")
fig, ax = plt.subplots(figsize=(12, 6))

df_cv.plot(kind='bar', ax=ax, width=0.8, edgecolor='black', alpha=0.8)

# Formatting
ax.set_title('Cross-Validation Performance (Train Set Only)', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Score', fontsize=14)
ax.set_xlabel('Machine Learning Model', fontsize=14)
ax.set_ylim(0.75, 1.0) # Zoom in to show differences clearly
ax.legend(loc='lower right', frameon=True, shadow=True)
plt.xticks(rotation=0)
plt.tight_layout()

# Save the chart
plt.savefig("data/vectorized/cv_bar_chart.png", dpi=300)
plt.show()


print("\nGenerating Test Set Confusion Matrix Heatmap...")
# Perfect Confusion Matrix from your final Test Set evaluation
cm_test = np.array([[8, 0], 
                    [0, 8]])

fig, ax = plt.subplots(figsize=(6, 5))

# Create Heatmap
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues', cbar=False,
            annot_kws={"size": 20, "weight": "bold"},
            xticklabels=['Predicted Economie', 'Predicted Sci-Fi'],
            yticklabels=['Actual Economie', 'Actual Sci-Fi'],
            ax=ax)

# Formatting
ax.set_title('Final Test Set Confusion Matrix\n(Hybrid SVM)', fontsize=14, fontweight='bold', pad=15)
plt.ylabel('True Label', fontsize=12, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
plt.tight_layout()

# Save the chart
plt.savefig("data/vectorized/test_confusion_matrix.png", dpi=300)
plt.show()

print(" Charts saved successfully in 'data/vectorized/' folder!")