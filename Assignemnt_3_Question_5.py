import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn import datasets
import matplotlib.pyplot as plt

# import all of our variables that we might need
from Assignemnt_3_Question_3 import (feature_train_data,feature_test_data,classification_train_data,classification_test_data,
                                     feature_matrix_of_without_column_classification,target_classification_y_label)
# this are empty lists that we will use to store values like accuracy and the specific K value
accuracy_list = []
k_value_list = []
individual_accuracy_data = []
list_of_random_k_values = [1,3,5,7,9]

# loop through each potential neighbor count in the provided list
for num_neighbors in list_of_random_k_values:
    # initialize the classifier with the current k value
    knn_model = KNeighborsClassifier(n_neighbors=num_neighbors)
    # train the model using the feature matrix and target labels
    knn_model.fit(feature_matrix_of_without_column_classification, target_classification_y_label.values.ravel())
    # generate the predictions using the dataset
    predicted_labels = knn_model.predict(feature_test_data) # Prediction
    # calculate the proportion of correct predictions and the raw accuracy score for comparison
    accuracy = accuracy_score(classification_test_data, predicted_labels)
    individual_accuracy_data.append(accuracy)
    k_value_list = [num_neighbors, accuracy]
    accuracy_list.append(k_value_list)#Example: K nearest neighbor model 26/32

# identify the highest accuracy score achieved during the loop
# find the index of the best score to determine the corresponding k value
max_value_of_accuracy = max(individual_accuracy_data)
max_value_of_k_value = individual_accuracy_data.index(max_value_of_accuracy) + 1

# define the columns for the summary dataframe
# create a structured table showing results for all k values
column_names_for_table = ["K-Value", "Accuracy"]
final_table_data_for_k_values_and_accuracy = pd.DataFrame(accuracy_list,columns = column_names_for_table)
# display the full results table to the console
print(final_table_data_for_k_values_and_accuracy)
# output the best performance metric and its associated k value
print(f"Max K-value: {max_value_of_accuracy} at k = {max_value_of_k_value}")


'''
How changing k affects the behavior of the model
• Why very small values of k may cause overfitting
• Why very large values of k may cause underfitting
====================================================
K value is how sensitive individual data points are when it comes to our model. 
A small K focuses more on closer neighbours. This results in our model being
more sensitive to patterns. A large K focuses on broader groups. Which makes
the model less sensitive to data points. 

When K is set to a very small number like k=1, the model 
becomes hyper-sensitive to every single data point in the training set.
Resulting in high variance because it follows the data too closely

As K increases to a very large value, 
the model starts to lose its ability to tell the difference
between different groups. Because the model is so simple
it becomes a victim to High bias.
'''


