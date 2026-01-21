#!/usr/bin/env python
# coding: utf-8

# <center><H1 style = "color: green">GERMAN CREDIT RISK ANALYSIS</H1> </center>

# ***

# ## Contents

# German Credit Dataset
# 1. Age (numeric)
# 2. Sex (text: male, female)
# 3. Job (numeric: 0 - unskilled and non-resident, 1 - unskilled and resident, 2 - skilled, 3 - highly skilled)
# 4. Housing (text: own, rent, or free)
# 5. Saving accounts (text - little, moderate, quite rich, rich)
# 6. Checking account (numeric, in DM - Deutsch Mark)
# 7. Credit amount (numeric, in DM)
# 8. Duration (numeric, in month)
# 9. Purpose (text: car, furniture/equipment, radio/TV, domestic appliances, repairs, education, business, vacation/others)

# 
# #### Import Libraries

# In[81]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# #### Load 'german_credit_data.csv' and store it in a dataframe

# In[82]:


df=pd.read_csv('german_credit_data.csv')


# #### View top 5 rows

# In[83]:


df.head()


# #### Do data analysis with the dataset ( shape of dataset,columns,null objects,unique elements)

# #### Shape

# In[84]:


df.shape


# #### Columns

# In[85]:


df.columns


# #### Number of null objects in each column

# In[86]:


df.isna().sum()


# ### Fill all null objects with 'Unknown'

# In[87]:


df.fillna('Unknown',inplace=True)
df.isna().sum()


# #### Unique elements in each column

# In[88]:


columns=[ 'Age', 'Sex', 'Job', 'Housing', 'Saving accounts', 'Checking account', 'Credit amount', 'Duration', 'Purpose', 'Risk']
for i in columns:
    print(f'Unique values in {i} =',df[i].unique())


# ##### Create a New column Id by replacing unnamed column

# In[89]:


df=df.rename(columns={'Unnamed: 0':'Id'})


# In[90]:


df.head()


# #### Find the information of the dataset
# 

# In[91]:


df.info()


# #### Find basic statistical information about the dataset

# In[92]:


df.describe()


# #### Fetch the following groupby results

# In[93]:


df.groupby(['Sex','Risk','Purpose']).size()


# In[94]:


df.groupby(['Purpose','Risk','Sex']).size()


# ## <span style = "color: orange"> Data Visualization </span>

# ### Plot the graphs shown below

# In[95]:


plt.figure(figsize=(4,3))
sns.countplot(x='Risk',data=df,palette=['blue','orange'])
plt.xlabel('Risk')
plt.ylabel('Total number of credit holders')
plt.show()


# In[96]:


plt.figure(figsize=(4,3))
sns.countplot(x='Sex',data=df,hue='Risk')
plt.xlabel('Sex')
plt.ylabel('Total number of credit holders')
plt.show()


# In[97]:


plt.figure(figsize=(10,6))
sns.countplot(x='Duration',data=df,hue='Risk')
plt.xlabel('Duration')
plt.ylabel('Total number of credit holders')
plt.show()


# In[98]:


sns.countplot(x='Sex',data=df,hue='Job',palette=['blue','green','orange','red'])
plt.xlabel('Sex')
plt.ylabel('Total number of credit holders')
plt.show()


# In[99]:


sns.countplot(x='Risk',data=df,hue='Job',palette=['blue','green','orange','red'])
plt.xlabel('Risk')
plt.ylabel('Total number of credit holders')
plt.show()


# In[100]:


sns.countplot(x='Risk',data=df,hue='Housing',palette=['blue','orange','green'])
plt.xlabel('Risk')
plt.ylabel('Total number of credit holders')
plt.show()


# In[101]:


g = sns.FacetGrid(df,col='Purpose',col_wrap=4,height=3,sharey=False)
g.map_dataframe(sns.countplot,x='Risk',hue='Sex',palette=['blue','orange']).add_legend()

for ax in g.axes.flatten():
     for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)      
        spine.set_edgecolor('black')
     ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()


# In[102]:


g = sns.FacetGrid(df,col='Job',col_wrap=4,height=3,sharey=False)
g.map_dataframe(sns.countplot,x='Risk',hue='Sex',palette=['blue','orange']).add_legend()

for ax in g.axes.flatten():
     for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)      
        spine.set_edgecolor('black')
     ax.tick_params(axis='x')

plt.tight_layout()
plt.show()


# In[103]:


sns.pairplot(df)
plt.show()


# In[104]:


plt.figure(figsize=(4,3))
sns.countplot(x='Risk',data=df,palette=['blue','orange'])
plt.show()


# # Preprocess the dataset:
# **We have to convert all categorical values into numerical values.**

# #### Convert purpose column using Dummy variables

# In[105]:


dummies=pd.get_dummies(df['Purpose'])
df = pd.concat([df, dummies], axis=1)
df.head()


# #### Use label encoding for rest of the categorical data

# In[106]:


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()



# In[107]:


categorical_columns=['Sex','Housing','Saving accounts','Checking account','Risk']
newdf=df.copy().drop(columns=['Id','Purpose'])
for i in categorical_columns:
    newdf[i]=le.fit_transform(newdf[i])


# In[108]:


newdf.head(2)


# ### Check the unique values in the new dataframe

# In[109]:


for i in newdf.columns:
    print(f'unique values in {i} are:',newdf[i].unique())


# ### Plot heatmap

# In[110]:


plt.figure(figsize=(10,10))
sns.heatmap(newdf.corr(numeric_only=True),annot=True,fmt='.1f')
plt.show()


# ## Select the Dependent(target) and Independent Variables:

# In[111]:


X=newdf.drop(columns=['Risk'])
y=newdf['Risk']


# # Standardize the data

# In[112]:


from sklearn.preprocessing import StandardScaler


# In[113]:


scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
X=pd.DataFrame(X_scaled,columns=X.columns)
X.head()


# # Split the data into training and testing set

# In[114]:


from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=100)


# # Models:

# ## Random Forest Classifier.
# ** Let's choose the best estimator and parameters :GridSearchCV**

# In[115]:


#let's check what params will be best suitable for random forest classification.
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn import metrics
from sklearn.model_selection import cross_val_score


# In[116]:


param_grid={'max_depth':[0.5,1,5,10],'n_estimators':[16,32,50,100],'n_jobs':[1,2],'random_state':[1,10,20,42]}


# In[117]:


gsv=GridSearchCV(RandomForestClassifier(),param_grid,scoring='accuracy')


# In[118]:


gsv.fit(X_train,y_train)


# In[119]:


print('Best parameters are:',gsv.best_params_)
print('Best score is:',gsv.best_score_)


# In[120]:


best_rf_model=gsv.best_estimator_
best_rf_model


# ### Check the accuracy score, Confusion metrics, Classification report and Cross val score

# In[121]:


from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.model_selection import cross_val_score


# In[122]:


y_pred=best_rf_model.predict(X_test)
print('Accuracy score is',accuracy_score(y_test,y_pred))
print('Confusion matrix:',confusion_matrix(y_test,y_pred))
print('Classification report:',classification_report(y_test,y_pred))
print('Cross validation score:',cross_val_score(best_rf_model, X, y, scoring='accuracy').mean())


# #### Visualize the confusion matrix

# In[123]:


sns.heatmap(confusion_matrix(y_test,y_pred),annot=True,fmt='d')
plt.show()


# ## SupportVectorClassifier:

# In[124]:


from sklearn.svm import SVC


# In[125]:


param_grid={'C': [0.75, 0.85, 0.95, 1], 'degree': [3, 4, 5],'kernel': ['linear', 'poly', 'rbf', 'sigmoid']}


# In[126]:


gsv=GridSearchCV(SVC(),param_grid)


# In[127]:


gsv.fit(X_train,y_train)


# In[128]:


print('Best estimator is:',gsv.best_estimator_)
print('Best parameters are:',gsv.best_params_)
print('Best score is:',gsv.best_score_)


# In[129]:


best_svm=gsv.best_estimator_
best_svm


# In[130]:


y_pred=best_svm.predict(X_test)


# In[131]:


print('Accuracy score is:',accuracy_score(y_test,y_pred))
print('Confusion matrix :',confusion_matrix(y_test,y_pred))
print('Classification report:',classification_report(y_test,y_pred))
print('Cross val score:',cross_val_score(best_svm,X,y,scoring='accuracy').mean())


# ## LogisticRegression

# In[132]:


from sklearn.linear_model import LogisticRegression


# In[133]:


model=LogisticRegression()


# In[134]:


model.fit(X_train,y_train)


# In[135]:


y_pred=model.predict(X_test)


# In[136]:


print('Accuracy score:',accuracy_score(y_test,y_pred))
print('Confusion matrix:',confusion_matrix(y_test,y_pred))
print('Classification report:',classification_report(y_test,y_pred))
print('Cross val score:',cross_val_score(model,X,y,scoring='accuracy').mean())


# ## AdaBoost: Classifier

# In[137]:


from sklearn.ensemble import AdaBoostClassifier


# In[138]:


model=AdaBoostClassifier(n_estimators=50,learning_rate=1,random_state=100)


# In[139]:


model.fit(X_train,y_train)


# In[140]:


y_pred=model.predict(X_test)


# In[141]:


print('Accuracy score:',accuracy_score(y_test,y_pred))
print('Confusion matrix:',confusion_matrix(y_test,y_pred))
print('Classification report:',classification_report(y_test,y_pred))
print('cross val report:',cross_val_score(model,X,y,scoring='accuracy').mean())


# #### View scores of the different models 

# In[142]:


data={'Models':['Random Forest Classifier','Logistic Regression','Gradient Boost Classifier','Support Vector Classifier'],
      'Score':[0.748,0.701,0.717,0.708]}
data1=pd.DataFrame(data,index=[0,1,2,3])


# In[143]:


data1


# ## ANALYZING THE RESULTS

# **So now we have to decide which one is the best model, and we have two types of wrong values:**
# 
# * False Positive, means they won't pay the loan(Risk:Yes), but the model thinks they will.
# * False Negative, means they will pay the loan(Risk:No), but the model said they won't.
# 
# **In my opinion:**
# 
# * Length of the dataset isn't enough, we need more data for better accuracy.

# ## PCA to Speed up Machine Learning Algorithms (Logistic Regression)
# Step 0: Import and use PCA. After PCA you will apply a machine learning algorithm of your choice to the transformed data

# In[144]:


from sklearn.decomposition import PCA


# In[145]:


pca=PCA(n_components=5)


# In[146]:


pca.n_components


# In[147]:


#Apply the mapping (transform) to both the training set and the test set.
train_X = pca.fit_transform(X_train)
test_X = pca.transform(X_test)


# **Step 1: Import the model you want to use**
# 
# In sklearn, all machine learning models are implemented as Python classes

# In[148]:


from sklearn.linear_model import LogisticRegression


# 
# **Step 2: Make an instance of the Model**

# In[149]:


# all parameters not specified are set to their defaults
# default solver is incredibly slow thats why we change it
# solver = 'lbfgs'
logisticRegr = LogisticRegression(solver = 'lbfgs')


# In[150]:


logisticRegr.fit(train_X,y_train)


# In[151]:


logisticRegr.score(train_X,y_train)


# In[152]:


prediction=logisticRegr.predict(test_X)


# In[153]:


#Confusion Matrix
from sklearn.metrics import confusion_matrix,accuracy_score


# In[154]:


print(confusion_matrix(y_test,prediction))


# In[155]:


accuracy_score(y_test,prediction)


# ## Model Deployment With Tkinter

# ### Import Tkinter Library

# In[156]:


from tkinter import *


# ### Define a function that will return the output of our prediction in an Entry box in tkinter window

# In[157]:


pd.set_option('display.max_columns', None)
newdf.head(1)


# In[158]:


housing_map = {'own': 1, 'free': 0, 'rent': 2}
savac_map = {'Unknown': 0, 'little': 1, 'quite rich': 3, 'rich': 4, 'moderate': 2}
checking_map = {'little': 1,'moderate' : 2, 'Unknown': 0, 'rich': 3}


# In[159]:


def getPrediction():
    age1 = int(age.get())
    job1 = int(job.get())
    credit1 = int(credit.get())
    duration1 = int(duration.get())

    resultbox.delete(0, END)

    gender_val = 1 if gender.get() == '1' else 0

    housing1 = housing_map[housing.get()]
    savac1 = savac_map[savac.get()]
    checkingac1 = checking_map[checkingac.get()]

    purpose_vars = {
        'radio/TV': 0,
        'education': 0,
        'furniture/equipment': 0,
        'car': 0,
        'business': 0,
        'domestic appliances': 0,
        'repairs': 0,
        'vacation/others': 0
    }

    selected = purpose.get()
    for key in purpose_vars:
        purpose_vars[key] = 1 if key == selected else 0

    input_data = [
        age1,
        gender_val,
        job1,
        housing1,
        savac1,
        checkingac1,
        credit1,
        duration1,
        purpose_vars['radio/TV'],
        purpose_vars['education'],
        purpose_vars['furniture/equipment'],
        purpose_vars['car'],
        purpose_vars['business'],
        purpose_vars['domestic appliances'],
        purpose_vars['repairs'],
        purpose_vars['vacation/others']
    ]

    result = model.predict(scaler.transform([input_data]))

    resultbox.insert(0, 'Good' if result[0] == 1 else 'Bad')


# ### Create Tkinter window and all necessary input and output boxes

# In[160]:


from tkinter.ttk import Combobox
window = Tk()
window.geometry("500x500")
window.title('German Credit Risk Analysis')

label = Label(window , text = 'Enter the Details here:', font=('calibre',10, 'bold')).pack()

agelabel = Label(window, text = 'Age')
age = Entry(window)
agelabel.pack()
age.pack()

gender = StringVar()
gender.set(1)
genderlabel = Label(window, text = 'Gender')
genderlabel.pack()
Radiobutton(window, text = 'male', variable = gender , value = 1).pack()
Radiobutton(window, text = 'female', variable = gender , value = 2).pack()

joblabel = Label(window, text = 'Job')
joblabel.pack()
job=Combobox(window)
job.pack()
job['values']=(2,1,3,0)
job.current(0)

housinglabel = Label(window, text = 'Housing')
housinglabel.pack()
housing=Combobox(window)
housing.pack()
housing['values']=('own','free','rent')
housing.current(0)

savaclabel = Label(window, text = 'Savings account')
savaclabel.pack()
savac=Combobox(window)
savac.pack()
savac['values']=('Unknown','little','quite rich','rich','moderate')
savac.current(0)

checkingaclabel = Label(window, text = 'Checking account')
checkingaclabel.pack()
checkingac=Combobox(window)
checkingac.pack()
checkingac['values']=('little','moderate','Unknown','rich')
checkingac.current(0)

creditlabel = Label(window, text = 'Credit Amount')
credit = Entry(window)
creditlabel.pack()
credit.pack()

durationlabel = Label(window, text = 'Duration')
duration = Entry(window)
durationlabel.pack()
duration.pack()

purposelabel = Label(window, text = 'Purpose')
purposelabel.pack()
purpose=Combobox(window)
purpose.pack()
purpose['values']=('radio/TV','education','furniture/equipment','car','business','domestic appliances','repairs','vacation/others')
purpose.current(0)

button = Button(window, text = 'Get Prediction',command=getPrediction).pack()

resultbox = Entry(window)
resultbox.pack()

window.mainloop()


# ***

# # <span style = "color:coral"> Great Job!  You Have Succesfully deployed your ML Model</span>
