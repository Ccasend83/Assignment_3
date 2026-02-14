import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# read in our csv table file into crimes_panda_csv_file_reader
crimes_panda_csv_file_reader = pd.read_csv("crime1.csv")

# turn our table into a pandas dataframe
crimes_panda_dataframe = pd.DataFrame(crimes_panda_csv_file_reader)

# isolate the specific row that we want, in this case it's ViolentCrimesPerPop
column_ViolentCrimesPerPop_in_crimes_dataframe = crimes_panda_dataframe["ViolentCrimesPerPop"]

# creating the histogram
# making the title and attaching label names to our a and y axis
plt.hist(column_ViolentCrimesPerPop_in_crimes_dataframe, bins=20, edgecolor='black')
plt.xlabel("Violent Crimes per Population")
plt.ylabel("Frequency of Jurisdictions")
plt.title("Distribution of Violent Crime Rates")
plt.show()

# creating the boxplot
# making the title and attaching label names to our a and y axis
plt.boxplot(column_ViolentCrimesPerPop_in_crimes_dataframe)
plt.xlabel("Violent Crimes per Population")
plt.ylabel("Frequency of Jurisdictions")
plt.title("Distribution of Violent Crime Rates")
plt.show()

'''
After generating the plots, write comments in your code describing:
• What the histogram shows about how the data values are spread
• What the box plot shows about the median
• Whether the box plot suggests the presence of outliers
'''
# as you can see from our hisogram, a majority of our values are on the left side of the graph
# this implies that there is some right skewness in our distribution. B

# the median on the boxplot shows us that the data is right skewed due to how the median is closer to the
# bottom of the box. Meaning the bulk of our data distributes to the left of the graph.

# there does not exist an outlier beyond the upper or lower fence indicated by no dots outside the fence of the boxplot.
# The upper fence on the boxplot being our max value and our lower fence being our minimum value.
