 complete logistic regression pipeline for detecting fraudulent insurance claims. 
 This project demonstrates real-world machine learning techniques including SMOTE for handling class imbalance, regularization (L1/L2), and evaluation metrics for imbalanced data.
Key Insights
What I Learned
Machine Learning Concepts
✅ Logistic regression from scratch (math → numpy → sklearn)
✅ Class imbalance handling with SMOTE
✅ L1 (Lasso) vs L2 (Ridge) regularization
✅ ROC-AUC and Precision-Recall metrics
✅ Why accuracy is misleading for imbalanced data
✅ Train/test splitting and stratification
✅ Feature scaling and normalization

Accuracy is Misleading 📊

Baseline has 94.8% accuracy but catches only 11% of fraud
Why? It predicts "legitimate" for everything (95% of data is legitimate)


SMOTE Fixes Class Imbalance ⚖️

Creates synthetic fraudulent examples
Recall jumps from 11% → 73% (catches 6.5× more fraud!)
Trade-off: precision drops (more false alarms)


Regularization Improves Generalization 🎯

L1/L2 prevent overfitting
Small ROC-AUC improvement (0.862 vs 0.844)
But generalizes better to unseen fraud patterns
Use ROC-AUC for Imbalanced Data 📈

ROC-AUC captures true model quality
Precision-Recall curves show the precision-recall tradeoff
Never rely on accuracy alone for imbalanced classification
