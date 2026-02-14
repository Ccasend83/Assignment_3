import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# read in our csv table file into crimes_panda_csv_file_reader
crimes_panda_csv_file_reader = pd.read_csv("crime1.csv")

# turn our table into a pandas dataframe
crimes_panda_dataframe = pd.DataFrame(crimes_panda_csv_file_reader)

# isolate the specific row that we want, in this case it's ViolentCrimesPerPop
column_ViolentCrimesPerPop_in_crimes_dataframe = crimes_panda_dataframe["ViolentCrimesPerPop"]

# finds the mean value of the column ViolentCrimesPerPop
mean_value_of_ViolentCrimesPerPop = column_ViolentCrimesPerPop_in_crimes_dataframe.mean()

# finds the standard deviation of the column ViolentCrimesPerPop
standard_deviation_of_ViolentCrimesPerPop = column_ViolentCrimesPerPop_in_crimes_dataframe.std()

# find the median value of the column ViolentCrimesPerPop
median_value_of_ViolentCrimesPerPop = column_ViolentCrimesPerPop_in_crimes_dataframe.median()

# these find the maximum and minimum values of ViolentCrimesPerPop
maximum_value_of_ViolentCrimesPerPop = column_ViolentCrimesPerPop_in_crimes_dataframe.max()
minimum_value_of_ViolentCrimesPerPop = column_ViolentCrimesPerPop_in_crimes_dataframe.min()

print(f"Data is taken from the crime1.csv file in the ViolentCrimesPerPop column.\n"
      f"Our values are\nMean Value: {mean_value_of_ViolentCrimesPerPop}\nStandard Deviation: "
      f"{standard_deviation_of_ViolentCrimesPerPop}\nMedian Value: {median_value_of_ViolentCrimesPerPop}\n"
      f"Maximum Value: {maximum_value_of_ViolentCrimesPerPop}\nMinimum Value: {minimum_value_of_ViolentCrimesPerPop}")

#Compare the mean and median. Does the distribution look symmetric or skewed? Explain briefly

# Our mean and median values are similar yet there appears to be a right skewness to our distribution.
# Our mean = 0.44 and our median = 0.39, since the mean is larger than our median that means our mean
# line is slightly to the right of our median. Making it right skewed however you could argue since it isn't
# a large difference between the two values the skewness is negligible

#If there are extreme values (very large or very small),
#which statistic is more affected: mean or median? Explain why

# Our minimum and maximum values are very extreme. Maximum = 1.0 and Minimum = 0.02, because of this our
# Mean value will be affected more since it takes all the values found in our ViolentCrimesPerPop column.
# Mean is calculated by taking the sum of all values and dividing by how many of those values exist in the data.
# because of that our mean is affected more by our extreme values.
