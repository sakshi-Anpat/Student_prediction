import pandas as pd
import matplotlib.pyplot as plt
import sys
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("========== ADVANCED STUDENT PERFORMANCE PREDICTION ==========")

# Load Dataset
file_path = input("Enter CSV file path: ")

try:
    df = pd.read_csv(file_path)
except:
    print("Error loading file!")
    sys.exit()

print("\nDataset Loaded Successfully!")
print(df.head())

# Convert numeric columns
df['StudyHours'] = pd.to_numeric(df['StudyHours'], errors='coerce')
df['Attendance'] = pd.to_numeric(df['Attendance'], errors='coerce')
df['PreviousMarks'] = pd.to_numeric(df['PreviousMarks'], errors='coerce')

# Convert target
df['Performance'] = df['Performance'].map({'Fail':0,'Pass':1})
df = df.dropna()

X = df[['StudyHours','Attendance','PreviousMarks']]
y = df['Performance']

# Train/Test Split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

# 🔥 Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,      # number of trees
    max_depth=None,
    random_state=42
)

model.fit(X_train,y_train)

# Evaluation
y_pred = model.predict(X_test)

print("\n========== MODEL RESULT ==========")
print("Accuracy:", round(accuracy_score(y_test,y_pred)*100,2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test,y_pred))

print("\nClassification Report:")
print(classification_report(y_test,y_pred))

# Feature Importance
importance = model.feature_importances_

print("\nFeature Importance:")
for i,col in enumerate(X.columns):
    print(col, ":", round(importance[i]*100,2), "%")

# Graph
plt.bar(X.columns, importance)
plt.title("Feature Importance")
plt.show()

# Prediction Loop
while True:
    print("\n====== Predict New Student ======")

    study=float(input("Study Hours: "))
    attendance=float(input("Attendance: "))
    marks=float(input("Previous Marks: "))

    new_data=pd.DataFrame([[study,attendance,marks]],
                          columns=['StudyHours','Attendance','PreviousMarks'])

    pred=model.predict(new_data)
    prob=model.predict_proba(new_data)

    if pred[0]==1:
        print("✅ Student will PASS")
    else:
        print("❌ Student will FAIL")

    print("Probability PASS:",round(prob[0][1]*100,2),"%")
    print("Probability FAIL:",round(prob[0][0]*100,2),"%")

    again=input("Predict another? (yes/no): ").lower()
    if again!="yes":
        break