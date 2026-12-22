# Decision_tree
A Decision Tree is a versatile, non-parametric supervised machine learning algorithm used for both classification and regression tasks. It mimics human decision-making by recursively partitioning the dataset into smaller subsets based on feature values, resulting in a tree-like structure of decision nodes and leaf nodes.  

<img width="800" height="400" alt="decision_tree_800x400" src="https://github.com/user-attachments/assets/8f2750e8-f53a-4390-803b-d7707437924e" />


[decision_tree_readme.md](https://github.com/user-attachments/files/36721254/decision_tree_readme.md)
# Decision Tree

## 📌 Overview

A **Decision Tree** is a versatile, non-parametric supervised machine learning algorithm used for both **classification** and **regression** tasks. It mimics human decision-making by recursively partitioning the dataset into smaller subsets based on feature values, resulting in a tree-like structure of decision nodes and leaf nodes.

This repository covers the core architecture, splitting criteria (Gini Impurity, Entropy, and MSE), overfitting prevention (pruning), evaluation metrics, and a practical Python implementation using Scikit-Learn.

## 🌳 How It Works: Key Terminology

* **Root Node:** The topmost node representing the entire dataset, which gets split into two or more homogeneous sets.
* **Decision (Internal) Node:** A node that splits into sub-nodes based on a specific feature condition (e.g., $\text{Age} \le 30$).
* **Leaf (Terminal) Node:** A node that does not split further and holds the final prediction (a class label for classification or a continuous value for regression).
* **Branch (Sub-tree):** A subsection of the entire tree representing the outcome of a decision test.
* **Depth:** The length of the longest path from the root node to a leaf node.

## 🧮 Mathematical Formulation (Splitting Criteria)

At each node, the algorithm greedily selects the feature and threshold that produce the "purest" child nodes.

### 1. For Classification

#### **Gini Impurity (CART Default)**
Measures the probability of a randomly chosen element being incorrectly labeled if it were randomly labeled according to the distribution of labels in the node:

$$
\text{Gini}(D) = 1 - \sum_{i=1}^{C} p_i^2
$$

Where $C$ is the number of classes and $p_i$ is the proportion of class $i$ in node $D$. A Gini score of $0$ indicates a completely pure node.

#### **Entropy & Information Gain (ID3 / C4.5)**
Entropy measures the level of disorder or uncertainty in a node:

$$
H(D) = - \sum_{i=1}^{C} p_i \log_2(p_i)
$$

Information Gain measures the reduction in entropy after splitting dataset $D$ on feature $A$:

$$
\text{IG}(D, A) = H(D) - \sum_{v \in \text{Values}(A)} \frac{|D_v|}{|D|} H(D_v)
$$

### 2. For Regression

#### **Mean Squared Error (MSE) Reduction**
For continuous targets, the tree splits nodes to minimize the variance (MSE) within each child node:

$$
\text{MSE}(D) = \frac{1}{|D|} \sum_{i \in D} (y_i - \bar{y}_D)^2
$$

Where $\bar{y}_D$ is the mean target value of the samples in node $D$.

## ✂️ Preventing Overfitting: Hyperparameters & Pruning

Unconstrained decision trees easily grow too deep and memorize training noise (**high variance / overfitting**). You can control tree complexity using:

* **Pre-Pruning (Early Stopping):**
  * `max_depth`: Maximum depth of the tree.
  * `min_samples_split`: Minimum number of samples required to split an internal node.
  * `min_samples_leaf`: Minimum number of samples required to be at a leaf node.
  * `max_features`: Maximum number of features to consider when looking for the best split.
* **Post-Pruning (Cost-Complexity Pruning):**
  * `ccp_alpha`: Grows the full tree first and then prunes branches that do not significantly improve performance relative to the complexity penalty $\alpha$.

## 📊 Evaluation Metrics

| Task | Metrics |
| :--- | :--- |
| **Classification** | Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix |
| **Regression** | MAE, MSE, RMSE, $R^2$ Score |

## 🚀 Quick Start & Implementation

### Prerequisites

Install the required Python libraries:

```bash
pip install numpy matplotlib scikit-learn
```

### Example Python Code (Classification)

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = load_iris()
X, y = data.data, data.target

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Initialize and train the Decision Tree Classifier
# Note: Feature scaling is NOT required for Decision Trees
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=4,
    random_state=42
)
model.fit(X_train, y_train)

# 4. Make predictions
y_pred = model.predict(X_test)

# 5. Evaluate the model
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 6. Inspect the learned decision rules
print("Decision Tree Rules:")
print(export_text(model, feature_names=data.feature_names))
```

## 📂 Repository Structure

```text
├── data/                   # Dataset files (CSV, Excel, etc.)
├── notebooks/              # Jupyter Notebooks with tree visualization & tuning
├── src/                    # Source code scripts for training and evaluation
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 🛠️ Pros and Cons

### ✅ Advantages

* **Highly Interpretable:** Easy to visualize and explain as a series of if-else rules ("white-box" model).
* **Minimal Data Preprocessing:** Requires **no feature scaling** (normalization/standardization) and handles non-linear relationships naturally.
* **Versatile:** Works well for both numerical and categorical features, as well as classification and regression tasks.
* **Built-in Feature Importance:** Automatically ranks features based on how much they reduce impurity.

### ❌ Limitations

* **Prone to Overfitting:** Deep trees can memorize noise and fail to generalize without proper pruning.
* **High Variance (Instability):** Small changes in the training data can result in a completely different tree structure.
* **Greedy Algorithm:** Makes locally optimal splits at each node, which does not guarantee a globally optimal tree.
* **Axis-Aligned Splits:** Can struggle with diagonal decision boundaries compared to linear models or SVMs.

> **Tip:** To overcome high variance and instability, consider ensemble methods built on Decision Trees such as **Random Forest** (Bagging) or **XGBoost / Gradient Boosting** (Boosting).

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](../../issues) or submit a pull request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
