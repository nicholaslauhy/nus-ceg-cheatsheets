# USER GUIDE: 
# TO use this you need to uncomment the specific part that you want to use
# Replace whatever coordinates that you want
# Open terminal: control + `
# Open file: control + o 
# To run script: python <python filename>
# cd <directory>: Change directory
# ls: list all of the folders/files inside
# tab button: help you autofill 
# arrow button up and down: track previous commands you wrote

# If conda not activated: conda activate base
# If you want to deactivate conda: conda deactivate base

# NOTE: m = equations, d = unknowns
# If over-determined system (m>d) , use ridge regression in primal form
# if under-determined system (m<d), use ridge regression in dual form 

# determinant - np.linalg.det()
# rank - np.linalg.matrix_rank()

# Chapter 4-6
# Linear regression of SINGLE output, estimate value of y
# Least square solution w
'''
import numpy as np
from numpy.linalg import inv
from sklearn.metrics import mean_squared_error

# X remains the same (features with bias column)
X = np.array([[1,1,2], 
              [1,0,6], 
              [1,1,0], 
              [1,0,5], 
              [1,1,7]])

# Y changed to SINGLE output (only first column from original)
Y = np.array([[1],
              [2],
              [3],
              [4],
              [5]])  # Shape: (5,) - 1D array

# Same normal equation formula
W = inv(X.T @ X) @ X.T @ Y

print("Weight matrix W shape:", W.shape)
print("W =", W)

# Make prediction for X = [1,3] based on calculated w 
newX = np.array([1,1,3])
newY = newX @ W
print("Prediction for y for [1,3]:", newY)

# Predicted y values based on X 
y_pred = X @ W 
print ("Predicted y based on X and w: ", y_pred)

# mean squared error
mse = mean_squared_error(Y[:,0], y_pred[:,0])
print("Mse: ", mse)
'''
# Linear regression WITH RIDGE REGRESSION
# NOTE: np.eye means identity matrix, keep trying size of matrix
# Just have to add + lambda * np.eye(size_of_matrix) to w
import numpy as np
from numpy.linalg import inv
from sklearn.metrics import mean_squared_error

# X remains the same (features with bias column)
X = np.array([[1,1], 
              [1,2], 
              [1,2.9]])

# Y changed to SINGLE output (only first column from original)
Y = np.array([[2],
              [4.1],
              [6.1],])  # Shape: (5,) - 1D array

# Same normal equation formula
W = inv(X.T @ X + 0.1* np.eye(2)) @ X.T @ Y

print("Weight matrix W shape:", W.shape)
print("W =\n", W)

# Make prediction for X = [1,3] based on calculated w 
newX = np.array([1,1.5])
newY = newX @ W
print("Prediction for y for [1,1.5]:", newY)

# Predicted y values based on X 
y_pred = X @ W 
print ("Predicted y based on X and w: ", y_pred)

# mean squared error
mse = mean_squared_error(Y[:,0], y_pred[:,0])
print("Mse: ", mse)

# Linear regression of MULTIPLE outputs
# Least square regression of multiple output
# NO POLYNOMIAL REGRESSION 
#(if you want POLY+LINEAR REGRESSION code is below)
'''
import numpy as np
from numpy.linalg import inv
from sklearn.metrics import mean_squared_error
X = np.array([[1,50,10], [1, 40, 7], [1, 65, 12], [1, 70, 5],
[1, 75, 4]])
Y = np.array([[9,3], [6,7], [5,6], [3,1], [2,9]])
W = inv(X.T @ X) @ X.T @ Y # since overdetermined
# W = X.T @ inv(X@ X.T) @ Y # if underdetermined
print(W)

# Predict when x1,x2 = [42,8]
newX=np.array([1, 42,8])
newY=newX@W
print("Y when x= [42,8]: ", newY)

# Predicted y values based on X 
y_pred = X @ W 
print ("Predicted y based on X: ", y_pred)

# mean squared error
mse = mean_squared_error(Y[:,0], y_pred[:,0])
# if got 2 y columns
mse2 = mean_squared_error(Y[:,1], y_pred[:,1])

print("Mean squared error y1: ", mse)
print("Mean squared error y2: ", mse2)
'''

# Linear and Polynomial REGRESSION with multiple outputs
'''
import numpy as np
from numpy.linalg import inv
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
X = np.array([[1,50,10], [1, 40, 7], [1, 65, 12], [1, 70, 5],
[1, 75, 4]])
Y = np.array([[9,3], [6,7], [5,6], [3,1], [2,9]])
W = inv(X.T @ X) @ X.T @ Y # since overdetermined
# W = X.T @ inv(X@ X.T) @ Y # if underdetermined
print("weights (linear) = \n",W)

# Predict when x1,x2 = [42,8]
newX=np.array([1, 42,8])
newY=newX@W
print("Y when x= [42,8] (linear): ", newY)

# Predicted y values based on X (usually useless)
y_pred = X @ W 
print ("Predicted y values: ", y_pred)

# mean squared error
mse = mean_squared_error(Y[:,0], y_pred[:,0])
# if got 2 y columns
mse2 = mean_squared_error(Y[:,1], y_pred[:,1])

print("Mean squared error y1: ", mse)
print("Mean squared error y2: ", mse2)

# Polynomial
Xpoly = np.array([[50,10], [40, 7], [65, 12], [70, 5],[75, 4]])
order = 3 
poly = PolynomialFeatures(order)
P = poly.fit_transform(Xpoly)
w_poly = P.T @ np.linalg.inv(P @ P.T) @ Y
print("weights (polynomial)= \n", w_poly)

x_predictpoly = np.array([[42,8]])
Pnew = poly.transform(x_predictpoly)
y_predictpoly = Pnew @ w_poly
print("y when x=[42,8] (polynomial) = ", y_predictpoly)
'''

# Linear Classification for multi class
# NO POLYNOMIAL REGRESSION
'''
import numpy as np
from numpy.linalg import inv
from sklearn.preprocessing import OneHotEncoder
# make sure to add the bias term in front
X = np.array([[1, 1, 1], [1, -1, 1], [1, 1, 3], [1, 1, 0]])
y_class = np.array([[1], [2], [1], [3]])

# Manually doing the one hot encoder based on y_class
Ytr_onehot = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]])
print("One-hot encoding manual")
print("Classes of y: ", y_class)
print("Manual onehot encoder: ", Ytr_onehot)

"""
# Using onehotencoder library
print("One-hot encoding function")
onehot_encoder=OneHotEncoder(sparse_output=False)
print(onehot_encoder)
Ytr_onehot = onehot_encoder.fit_transform(y_class)
print(Ytr_onehot)
"""

## Linear Classification of new test/sample data
print("Estimated W")
W = inv(X.T @ X) @ X.T @ Ytr_onehot
print(W)
X_test = np.array([[1, 6, 8], [1, 0, -1]])
yt_est = X_test@W
print("Predicted Y matrix") 
print(yt_est)

## This is for signum discrimination
# yt_class = [[1 if y == max(x) else 0 for y in x] for x in yt_est ] 
# print("Class Label based on Y")   
# print(yt_class)
'''

# IMPT IMPT IMPT
# Linear classification, Polynomial Classification 
# (multi-class classification -MORE THAN 2 classes)
'''
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
m_list = [[1, 1,2,3], [1, 4,0,6], [1, 1,1,0], [1, 0,1,2], [1, 5,7,-2], [1, -1,4,0]]
X = np.array(m_list)

# Manual OHE
y = np.array([[1,0,0], [1,0,0], [0,1,0], [0,0,1], [0,1,0], [0,0,1]])

# Left inverse
w = np.linalg.inv(X.T @ X) @ X.T @ y 
print("w of linear =\n",w)
predict_y = X@w
print("Predicted y (linear) =\n", predict_y)

# Predict when x = [1,-2,3]
Xnew = [[1, 1,-2,3]]
Ynew = Xnew@w
print("Y if X=[1,-2,3] is", Ynew)

# Polynomial classification
#IMPT
# Polynomial features will add a bias to it already 
# NOTE: linear classification just use order=1
order = 3
origX= np.array([[1,2,3],[4,0,6], [1,1,0], [0,1,2], [5,7,-2], [-1,4,0]])
poly = PolynomialFeatures(order)
P = poly.fit_transform(origX)

# W in primal/dual form
# w_poly = np.linalg.inv(P.T @ P) @ P.T @ y # Primal (overdetermined) - tall
w_poly = P.T@ np.linalg.inv(P @ P.T) @ y # Dual (underdetermined) - wide
print("w of polynomial =\n", w_poly)

predict_yp=P@w_poly
print("Predicted y (polynomial) = \n",predict_yp)

# Prediction for [1,-2,3]
predict_poly = np.array([[1,-2,3]])
X_poly = poly.transform(predict_poly)
order3_ans = X_poly @ w_poly
print("predicted class when x=[1,-2,3] = ", order3_ans)
'''

# Polynomial + linear CLASSIFICATION 
# using signum discrimination (a>=0 = 1, a<0 = -1) 
# Find weight of specific factor
# y values of linear + polynomial
# NOTE: polynomial features will already add a 1 column to the left side dont need to add!!
'''
from sklearn.preprocessing import PolynomialFeatures
import numpy as np
# X for linear classification (same steps as linear regression)
# just how you read the info is different
X1 = np.array([[1,4], [1,7], [1,10], [1,2], [1,3], [1,9]])

# X for polynomial classification
X = np.array([[4], [7], [10], [2],[3],[9]])
y = np.array([[-1], [-1], [-1], [1],[1],[1]])

## LINEAR classification
w = np.linalg.inv(X1.T @ X1) @ X1.T @ y
print("Linear regression weights: \n", w)

# y value (linear)
y_linear = X1 @ w
print("y(linear) = \n",y_linear)

# Prediction of 6
# ADD THE BIAS FOR LINEAR
Xt = np.array([[1,6]])
y_predict = Xt @ w
print("Prediction when x = [6] (linear): ", y_predict)

# Predict class
y_class_predict = np.sign(y_predict)
print("Class prediction for y: ", y_class_predict)

# POLYNOMIAL classification
# primal when P is overdetermined
# dual when P is underdetermined
order = 4
poly = PolynomialFeatures(order)

P = poly.fit_transform(X) # polynomial features will auto add 1 column
if P.shape[0] >= P.shape[1]:
    # overdetermined (primal)
    Wp = np.linalg.pinv(P.T @ P) @ P.T @ y
else:
    # underdetermined (dual)
    Wp = P.T @ np.linalg.inv(P @ P.T) @ y 

# Get feature names
feature_names = poly.get_feature_names_out(['x1'])

# Display weight for x1^2
print("Feature weights:")
for i, name in enumerate(feature_names):
    print(f"{name:>6s}: {Wp[i,0]:.4f}")

# Predict for new point [x1=10, x2=4.5]
# FOR THIS ONE DONT ADD THE BIAS
Xt_poly = np.array([[6]])
Pt = poly.transform(Xt_poly)
y_poly_pred = Pt @ Wp
print("\n[Polynomial] Prediction when x=[6]:", y_poly_pred)
print("[Polynomial] Class:", np.sign(y_poly_pred))

# y value polynomial
y_poly = P @ Wp
print("y(polynomial) = \n", y_poly)
'''

#(TA'S CODE)
#Polynomial and linear weights and mse training and test only
'''
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
import numpy as np

def PolyReg(n, X_train, y_train, X_test=None, y_test=None, lmd=0.0):
    """
    perform linear regression or polynomial regression

    Parameter
    ---
    n : int
        order of regression (n=1: linear regression)
    X_train : np.ndarray
        raw training features (d*m), one row is one sample
    y_train : np.ndarray
        raw training labels (n*m), one row is one sample
    X_test : np.ndarray
        raw test features
    y_test : np.ndarray
        raw test labels
    lmd : float
        L2 regularization (ridge)
    """
    poly = PolynomialFeatures(n)
    Ptr = poly.fit_transform(X_train)
    Pts = poly.fit_transform(X_test)

    if Ptr.shape[0] > Ptr.shape[1]:
        # if tall, use primal
        w = np.linalg.inv(Ptr.T @ Ptr + lmd*np.identity(Ptr.shape[1])) @ Ptr.T @ y_train
    else:
        # if wide, use dual
        w = Ptr.T @ np.linalg.inv(Ptr @ Ptr.T + lmd*np.identity(Ptr.shape[0])) @ y_train
        
    # use trained w to see the MSE of training data
    y_train_hat = Ptr@w
    MSE_train = mean_squared_error(y_train, y_train_hat)
    
    # use trained w to make predictions based on X_test, calculate the MSE of prediction
    y_test_pred = Pts@w
    MSE_test = mean_squared_error(y_test, y_test_pred)

    d = X_train.shape[1]
    input_feature_names = [f"x{i}" for i in range(d)]
    feature_names = poly.get_feature_names_out(input_feature_names)
    
    return w, feature_names,MSE_train, MSE_test

# --- Example data --- (REPLACE CODE WITH YOUR ACTUAL NUMBERS)
X_train = np.array([[3, 3.5],
                    [9, 2.3],
                    [7, 5],
                    [2, 7]])
y_train = np.array([[-1], [1], [-1], [-1]])

X_test = np.array([[10, 4.5]])
y_test = np.array([[1]])  # assume true label = 1

# --- Call function ---
w, feature_names,MSE_train, MSE_test = PolyReg(n=2, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)

print("\nWeights by term:")
for name, weight in zip(feature_names, w.flatten()):
    print(f"{name:10s}: {weight:.4f}")
print("Training MSE:", MSE_train)
print("Test MSE:", MSE_test)
'''

# Reshape into a column
'''
import numpy as np
A = np.array([1,2,3,4,5,6])
A_column = A.reshape(-1,1)
'''

# Reshape into a row
'''
import numpy as np
import pandas as pd
A = np.array([1,2,3,4,5,6])
A_row = A.reshape(1,-1)
print(A_row)
'''

# Chapter 7 
# Calculate pearson's coefficient for 3 features wrt target y
# IMPT: Make sure to take ABSOLUTE value when choosing variables 
#(dont care if negative or positive coeff unless stated otherwise)
# Method 1: Using pandas.dataframe.corr
'''
import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt
# 5 data points, 3 features and target y
data = {
    'Feature1': [0.3510, 2.1812, 0.2415, -0.1096, 0.1544],
    'Feature2': [1.1796, 2.1068, 1.7753, 1.2747, 2.0851],
    'Feature3': [-0.9852, 1.3766, -1.3244, -0.6316, -0.8320],
    'Target y': [0.2758, 1.4392, -0.4611, 0.6154, 1.0006]
}
df_data = pd.DataFrame(data)
print(df_data)
df_corr = df_data.corr('pearson')
print(df_corr)
'''

# Method 2: using numpy.corrcoef
'''
import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt
np_data = np.array([
    [0.3510, 2.1812, 0.2415, -0.1096, 0.1544],
    [1.1796, 2.1068, 1.7753, 1.2747, 2.0851],
    [-0.9852, 1.3766, -1.3244, -0.6316, -0.8320],
    [0.2758, 1.4392, -0.4611, 0.6154, 1.0006]
])
print("Datapoints = \n", np_data)
# rowvar is set to be True (default) since each row is a feature(variable), while each column is a datapoint
np_corr = np.corrcoef(np_data)
print("Pearson's coefficient = \n",np_corr)
'''

# Ridge regression, Polynomial Regression with regularisation 
'''
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Training data
X_train = np.array([[-10],[-8],[-3],[-1],[2],[7]])
y_train = np.array([[4.18],[2.42],[0.22],[0.12],[0.25],[3.09]])

# Testing data
X_test = np.array([[-9],[-7],[-5],[-4],[-2],[1],[4],[5],[6],[9]])
y_test = np.array([[3],[1.81],[0.80],[0.25],[-0.19],[0.4],[1.24],[1.68],[2.32],[5.05]])

# Polynomial regression
poly = PolynomialFeatures(1)
P1 = poly.fit_transform(X_train)
print("P1 = \n", P1)

# Ridge regression - train model and execute test
def PolyReg(n, X_train, y_train, X_test, y_test, lmd):
    poly = PolynomialFeatures(n)
    Ptr = poly.fit_transform(X_train)
    Pts = poly.fit_transform(X_test)
    
    if Ptr.shape[0] > Ptr.shape[1]:
        # if tall, use primal (more rows than columns)
        w = np.linalg.inv(Ptr.T @ Ptr + lmd*np.identity(Ptr.shape[1])) @ Ptr.T @ y_train
    else:
        # if wide, use dual (more columns than rows)
        w = Ptr.T @ np.linalg.inv(Ptr @ Ptr.T + lmd*np.identity(Ptr.shape[0])) @ y_train
        
    # Evluate performance using MSE
    # use trained w to see the MSE of training data
    y_train_hat = Ptr@w
    MSE_train = mean_squared_error(y_train, y_train_hat)
    
    # use trained w to make predictions based on X_test, calculate the MSE of prediction
    y_test_pred = Pts@w
    MSE_test = mean_squared_error(y_test, y_test_pred)
    
    return w, MSE_train, MSE_test

# Assuming you want a polynomial power 3 regression, with 0.01 lambda
# weight for power 3 = w0x0+ w1x1+ w2x2+ w3x3 (should get a 4x1 matrix)
w, MSE_train, MSE_test = PolyReg(3, X_train, y_train, X_test, y_test, 0.01) # power = 3, lambda = 0.01
print("W = \n", w)
'''

# Calculates gini, entropy, misclassification rate for overall and depth
'''
import numpy as np

def calculate_impurity(data):
    total_count = np.sum(data)
    if len(np.shape(data))==1:
        probability = data/np.sum(data)
        impurity_gini = 1 - sum(probability**2)
        impurity_entropy = np.multiply(-probability, np.log2(probability)).sum()
        impurity_mscls = 1 - probability.max()

        print(f'For totally {total_count} datapoints,\nGini impurity: {impurity_gini}\nEntropy impurity: {impurity_entropy}\nMisclassification impurity: {impurity_mscls}')
    
    else:
        node_count = np.expand_dims(np.sum(data, axis=1),axis=1)
        depth_probability = node_count/np.sum(data)
        node_probability = data/node_count

        # using gini
        node_gini = 1 - np.sum(node_probability**2,axis=1,keepdims=True)
        depth_gini = np.multiply(node_gini, depth_probability).sum()

        # using entropy
        node_entropy = np.sum(np.multiply(-node_probability, np.ma.log2(node_probability).filled(0)), axis=1, keepdims=True)
        depth_entropy = np.multiply(depth_probability, node_entropy).sum()

        # using misclassification rate
        node_miscls = 1 - np.max(node_probability, axis=1, keepdims=True)
        depth_miscls = np.multiply(node_miscls, depth_probability).sum()

        print(f'For totally {total_count} datapoints')
        print(f'{data.shape[0]} nodes are included')
        print(f'Overall Gini impurity: {depth_gini}, \nNode Gini: \n{node_gini}\n')
        print(f'Overall Entropy impurity: {depth_entropy}, \nNode Entropy: \n{node_entropy}\n')
        print(f'Overall Misclassification impurity: {depth_miscls},\nNode Misclassification:\n{node_miscls}')
        
master_node = np.array([5,5,8]) # in terms of class A, B, C respectively
depth1 = np.array([[4,6,0], [1,5,2]]) # two branches, also split in terms of A, B, C
calculate_impurity(depth1) # only the impurity of B and C
'''

# Chapter 9 
'''
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import datasets
from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn import metrics

datapoints = np.array([[0.2,2.1], 
                       [0.7,1.5], 
                       [1.8,5.8], 
                       [2.2,6.1], 
                       [3.7,9.1], 
                       [4.1,9.5], 
                       [4.5,9.8], 
                       [5.1,12.7], 
                       [6.3,13.8], 
                       [7.4,15.9]])

# x is the first digit, y is the second digit
X = datapoints[:,0]
y = datapoints[:,1]
threshold = 3

# mean of all y
y_mean = y.mean()
print("mean of all y =", y_mean)

# SSE at root (before any split)
sse_root = ((y - y_mean)**2).sum()
print("SSE at root =", sse_root)

# MSE at root
mse_root = sse_root / len(y)
print("MSE at root =", mse_root)

# points less than 5
yL = y[np.where(X<3)]

# mean of the points that are less than 5
yL_mean = y[np.where(X<3)].mean()
print("average of points less than 3 =", yL_mean)

# points greater than equal to 5
yR = y[np.where(X>=3)]

# mean of the points that are greater than equal to 5
yR_mean = y[np.where(X>=3)].mean()
print("average of points more than equal to 3 =", yR_mean)

# Sum of squared error for yL (left branch mse)
sseL = ((yL - yL_mean)**2).sum()
print("sum of sq error left = ", sseL)

# sum of squared error for yR (right branch mse)
sseR = ((yR - yR_mean)**2).sum()
print("sum of sq error right =", sseR)

# overall mse at depth 1
overall_mse = (sseL + sseR) / len(y)
print("overall mse = ", overall_mse)

# Plot showing the points
plt.scatter(X,y)
plt.hlines(y=yL_mean, xmin=X.min(), xmax=5, colors='red', label='mean for x<5') # horizontal red line represent x<5
plt.hlines(y=yR_mean, xmin=5, xmax=X.max(), colors='green', label='mean for x>=5') # horizontal green line represent x>=5
plt.vlines(x=5, ymin=yL_mean, ymax=yR_mean) # vertical line at threshold which is x=5
plt.legend()
plt.title('DT regressor')
plt.show()
'''

# Chapter 5 and 6
# Finals Q1 Script 
# Linear and polynomial classification signum discrimination
# NOTE: If not signum just remove y_class_predict and yp_class_predict
'''
# Linear classification (signum discrimination)
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
m_list = [[1, 4], [1, 7], [1, 10], [1, 2], [1, 3], [1, 9]]
X = np.array(m_list)
leftinv_X = np.linalg.inv(X.T @ X) @ X.T
y = np.array([-1, -1, -1, 1, 1, 1])
w = leftinv_X.dot(y)
print("w of linear =",w)
predict_y = X@w
print("Predicted y (linear) =", predict_y)

y_class_predict = [[1 if x >=0 else -1 ] for x in predict_y ]
print("Class of y (linear) = ",y_class_predict)
Xnew = [[1, 6]]
Ynew = Xnew@w
print("Y if X=6 is", Ynew)

# Polynomial classification
# Polynomial features will add a bias to it already 
# NOTE: linear classification just use order=1
order = 4
origX= np.array([[4],[7], [10], [2], [3], [9]])
poly = PolynomialFeatures(order)
P = poly.fit_transform(origX)
w_poly = np.linalg.inv(P.T @ P) @ P.T @ y
print("w of polynomial =", w_poly)
predict_yp=P@w_poly
print("Predicted y (polynomial) = ",predict_yp)
yp_class_predict = [[1 if x >=0 else -1 ] for x in predict_yp ]
print("Class of y (polynomial) = ",yp_class_predict)
'''

# Polynomial and Linear REGRESSION + Linear regression MSE
'''
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
import numpy as np

def PolyReg(n, X_train, Y_train, lmd=0.0):
    """
    Polynomial regression (or linear if n=1) with optional ridge (l2) regularization.
    
    X_train : (m, d)
    Y_train : (m, k)   # here k = 2 (cognitive, depressive)
    """
    poly = PolynomialFeatures(n, include_bias=True)
    P = poly.fit_transform(X_train)   # design matrix (m, D)

    m, D = P.shape
    Y_train = np.asarray(Y_train)
    if Y_train.ndim == 1:
        Y_train = Y_train.reshape(-1, 1)

    # primal / dual closed form
    if m > D:
        # tall matrix: (P^T P + λI)^(-1) P^T Y
        w = np.linalg.inv(P.T @ P + lmd * np.identity(D)) @ P.T @ Y_train
    else:
        # wide matrix: P^T (P P^T + λI)^(-1) Y
        w = P.T @ np.linalg.inv(P @ P.T + lmd * np.identity(m)) @ Y_train

    # training predictions + MSE per output column
    Y_hat = P @ w
    mse_per_output = ((Y_train - Y_hat) ** 2).mean(axis=0)

    return w, poly, mse_per_output

# X and Y array, and X you want to predict
X = np.array([
    [50, 10],
    [40,  7],
    [65, 12],
    [70,  5],
    [75,  4]
], dtype=float)

Y = np.array([
    [9, 3],
    [6, 7],
    [5, 6],
    [3, 1],
    [2, 9]
], dtype=float)

x_new = np.array([[42, 8]])   # (x1, x2) = (42, 8)

# Linear Regression (order 1) + MSE
w_lin, poly_lin, mse_lin = PolyReg(1, X, Y)

print("Linear regression MSE (cognitive): ", mse_lin[0])
print("Linear regression MSE (depressive):", mse_lin[1])

# Predict (42,8) linear regression
P_new_lin = poly_lin.transform(x_new)   # shape (1, D)
y_new_lin = P_new_lin @ w_lin           # shape (1, 2)

cog_lin = y_new_lin[0, 0]
dep_lin = y_new_lin[0, 1]

print("Linear prediction (cognitive): ", cog_lin)
print("Linear prediction (depressive):", dep_lin)

# Predict (42,8) for polynomial regression order 3
w_cub, poly_cub, mse_cub = PolyReg(3, X, Y)

P_new_cub = poly_cub.transform(x_new)
y_new_cub = P_new_cub @ w_cub

cog_cub = y_new_cub[0, 0]
dep_cub = y_new_cub[0, 1]

print("Polynomial prediction (cognitive): ", cog_cub)
print("Polynomial prediction (depressive):", dep_cub)
'''

# MSE for regression tree and different thresholds
# compare which MSE is the best! 
'''
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
#main
#Input (x = input data) and Output (matrix y)
x = np.array([0.5, 0.6, 1.0, 2.0, 3.0, 3.2, 3.8])
y = np.array([0.19, 0.23, 0.28, 0.42, 0.53, 0.75, 0.80])
#sort
sort_index = x.argsort()
x = x[sort_index]
y = y[sort_index]

def find_best_split(y, x):
    """
    y = target values (output)
    x = feature values (input), MUST match y order
    """

    N = len(y)
    sq_err_vec = np.zeros(N - 1)
    meansq_err_vec = np.zeros(N - 1)

    for index in range(N - 1):
        # split the data
        yL = y[:index + 1]
        yR = y[index + 1:]

        # compute means
        mL = np.mean(yL)
        mR = np.mean(yR)

        # squared errors
        errL = np.sum((yL - mL) ** 2)
        errR = np.sum((yR - mR) ** 2)

        # overall MSE
        sq_err_vec[index] = errL + errR
        meansq_err_vec[index] = sq_err_vec[index] / N

        # compute midpoint threshold safely
        left_val = x[index]
        right_val = x[index + 1]

        if left_val == right_val:
            threshold = left_val
        else:
            threshold = (left_val + right_val) / 2

        # print threshold + MSE for this split
        print(f"threshold {threshold:.4f} → MSE {meansq_err_vec[index]:.8f}")

    # summary
    print("\nMSE list for input:")
    print(meansq_err_vec)

    best_index = np.argmin(meansq_err_vec)
    best_threshold = (x[best_index] + x[best_index + 1]) / 2

    print(f"\nBest split:")
    print(f"threshold {best_threshold:.4f} → MSE {meansq_err_vec[best_index]:.8f}")

    return y[:best_index + 1], y[best_index + 1:]

find_best_split(y,x)
'''