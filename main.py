#import dependencies
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# load dataset

loan_dataset = pd.read_csv("loan_dataset.csv")

#print(loan_dataset.head())
#print(type(loan_dataset))

# number of rows and columns
#print(loan_dataset.shape)

#statistical measures
#print(loan_dataset.describe())

# number of missing values in each column
#print(loan_dataset.isnull().sum())

# dropping missing values
loan_dataset = loan_dataset.dropna()
#print(loan_dataset.isnull().sum())

# label encoding/one-hot encoding
loan_dataset.replace({"Loan_Status": {"N": 0, "Y" : 1}}, inplace=True)

#print(loan_dataset.head())

# Dependent column values
#print(loan_dataset['Dependents'].value_counts())
#print(loan_dataset['Property_Area'].value_counts())

# replacing the value of 3+ to 4
loan_dataset = loan_dataset.replace(to_replace='3+', value=4)
#print(loan_dataset['Dependents'].value_counts())

# Data Visualization

# education & loan status
sns.countplot(x="Education", hue="Loan_Status", data=loan_dataset)
#plt.show()

# marital status & loan status
sns.countplot(x="Married", hue="Loan_Status", data=loan_dataset)
#plt.show()

# convert categorical columns to numerical values
loan_dataset.replace({"Married": {"No": 0, "Yes" : 1}, "Gender": {"Male":1, "Female": 0}, "Self_Employed": {"No":0, "Yes":1}, 
                      "Property_Area": {"Rural":0, "Semiurban":1, "Urban":2}, "Education": {"Graduate":1, "Not Graduate":0}}, inplace=True)
#print(loan_dataset.head())


# seperate feature data and target/label data
X = loan_dataset.drop(columns =["Loan_ID", "Loan_Status"], axis=1)
Y = loan_dataset["Loan_Status"]

#print(X)
#print(Y)

# Train Test Split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.1, stratify = Y, random_state = 2)
#print(X.shape, X_train.shape, X_test.shape)
#print(Y.shape, Y_train.shape, Y_test.shape)

# Training the model: Support Vector Machine Model
classifier = svm.SVC(kernel="linear")

classifier.fit(X_train, Y_train)

# Model Evaluation

# accuracy score

X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
#print("Accuracy on training data : " , training_data_accuracy)

X_test_prediction = classifier.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
#print("Accuracy on test data : " , test_data_accuracy)


# Making a predictor system
input_data = X_train.iloc[4, :]
input_data_np = np.asarray(input_data)
input_data_reshape = input_data_np.reshape(1,-1)
y_pred = classifier.predict(input_data_reshape)

if y_pred == 1:
    print("Loan has been approved")
else:
    print("Loan has been rejected.")
