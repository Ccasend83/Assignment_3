import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn import datasets
import matplotlib.pyplot as plt
from Assignemnt_3_Question_3 import (feature_train_data,feature_test_data,classification_train_data,classification_test_data,
                                     feature_matrix_of_without_column_classification,target_classification_y_label)

# import our values we generated in question 3

# assign our knn model with a k value of 5
knn_model = KNeighborsClassifier(n_neighbors=5)

# fit our x and y components into our model
knn_model.fit(feature_matrix_of_without_column_classification, target_classification_y_label.values.ravel())  # Train model

# use our model to make a prediction
# make the variables that will store our confusion matrix, accuracy, precision, recall, and f1-score
predicted_labels = knn_model.predict(feature_test_data)  # prediction
confusion_matrix = confusion_matrix(classification_test_data, predicted_labels) # confusion matrix
accuracy = accuracy_score(classification_test_data, predicted_labels) # accuracy
precision = precision_score(classification_test_data, predicted_labels) # precision
recall = recall_score(classification_test_data, predicted_labels) # recall
f1_score = f1_score(classification_test_data, predicted_labels) # f1-score

print(f"Confusion Matrix: {confusion_matrix}\nAccuracy: {accuracy}\nPrecision: {precision}\nRecall: {recall}\nF1-score: {f1_score}")
'''
• What True Positive, True Negative, False Positive, and False Negative mean in the context
of kidney disease prediction?   
• Why accuracy alone may not be enough to evaluate a classification mode?

• Which metric is most important if missing a kidney disease case is very serious, and why?
===========================================================================================
When our model makes a prediction, the result can be one of four things
-True positive(TP) meaning that the model correctly predicted a person has kidney disease
-False positive(FP) meaning that the model incorrectly predicts a person has the disease when they are actually healthy
-True negative(TN) meaning that the model correctly predicted a does not have kidney disease
-False negative(FN) meaning that the model incorrectly predicts a person does not have kidney disease when they
actually do

Accuracy measures the percentage of total correct guesses however an issue with Accuracy is that 
it is vulnerable to class imbalance. Class Imbalance is when a model can achieve high accuracy
but it achievs it by ignoring other smaller groups to achieve it.

If missing a kidney disease case is considered very serious, Recall is a very important metric.
Recall calculates the percentage of actual sick people that the model actually caught. In this
case where kidney disease could be a life threatening issue, it is much safer to have a model
that has a higher FP rate compared to a more specific model.
'''

