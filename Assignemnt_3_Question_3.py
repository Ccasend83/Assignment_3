import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn import datasets
import matplotlib.pyplot as plt


# read in our csv table file into crimes_panda_csv_file_reader
kidney_diseas_panda_csv_file_reader = pd.read_csv("kidney_disease.csv")

# turn our table into a pandas dataframe
kidney_disease_panda_dataframe = pd.DataFrame(kidney_diseas_panda_csv_file_reader)

# strip whitespace from all string columns first
kidney_disease_panda_dataframe = kidney_disease_panda_dataframe.apply(
    lambda x: x.str.strip() if x.dtype == "object" else x)

# define the mapping, specifically for columns that have strings
mapping = {
    'abnormal': 0, 'normal': 1,'notpresent': 0, 'present': 1,'no': 0, 'yes': 1,'poor': 0, 'good': 1,'notckd': 0, 'ckd': 1}

# replace the strings in our data set with either 0 and 1
# both respectively representing either an ON or OFF
kidney_disease_panda_dataframe = kidney_disease_panda_dataframe.replace(mapping)

# convert the entire dataframe to numeric.
# any remaining strings that couldn't be mapped will become <None>, then filled with 0.
kidney_disease_panda_dataframe = kidney_disease_panda_dataframe.apply(pd.to_numeric, errors='coerce')
kidney_disease_panda_dataframe = kidney_disease_panda_dataframe.fillna(0)

# make a feature matrix with every column except column "classification"
feature_matrix_of_without_column_classification = (kidney_disease_panda_dataframe.loc[:, kidney_diseas_panda_csv_file_reader.columns != "classification"])

# our y label will be the column "classification"
target_classification_y_label = kidney_disease_panda_dataframe.loc[:,["classification"]]


# this is our train_test_split function
feature_train_data,feature_test_data,classification_train_data,classification_test_data = (
    train_test_split(feature_matrix_of_without_column_classification, target_classification_y_label, test_size=0.30,
                    random_state=40))

'''
After performing the split, write comments in your code explaining:
• Why we should not train and test a model on the same data
• What the purpose of the testing set is
'''

# we shouldn't train and test a model on the same data because doing so causes overfitting. Overfitting is when
# our model is fails to be respresentative of different data added. It isn't able to capture new data resulting
# in bad generalization. It doesn't actually learn patterns found in the data and instead hard codes itself to
# predict the same trends.

# it serves the purpose of the testing set is check the performance of model on new data.
# We take a part of the data out (in this case 30%) and use that to compare the accuracy of our model.
# It's useful tool to check if the model can generalize new data or just applying the training set.