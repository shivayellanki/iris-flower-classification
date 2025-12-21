# 🌸 Iris Flower Classification using Decision Tree

This project demonstrates a complete machine learning pipeline for classifying
Iris flower species using a Decision Tree classifier.

## 📌 Problem Statement
Given the measurements of iris flowers:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width  

Predict the species of the flower:
- Setosa
- Versicolor
- Virginica

---

## 🛠️ Technologies Used
- Python
- Pandas
- Scikit-learn

---

## 📊 Dataset
- Iris Dataset (150 samples)
- 4 numerical features
- 3 target classes

---

## 🔍 Steps Performed
1. Loaded the dataset using Pandas  
2. Separated features and target variable  
3. Split data into training and testing sets (80/20)  
4. Trained a Decision Tree Classifier  
5. Predicted test data  
6. Evaluated the model using:
   - Accuracy Score
   - Confusion Matrix  

---

## ✅ Results
- **Accuracy:** ~96%
- The confusion matrix shows high classification performance with minimal errors.

---

## ▶️ How to Run
```bash
pip install pandas scikit-learn
python iris_decision_tree.py
