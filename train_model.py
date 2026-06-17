import pandas as pd

data = pd.read_csv("student_data.csv")

print(data.head())
print(data.info())
print(data.describe())
import matplotlib.pyplot as plt

plt.scatter(data['Attendance'],
            data['FinalMarks'])

plt.xlabel("Attendance")
plt.ylabel("Final Marks")
plt.title("Attendance vs Final Marks")
plt.show()
X = data[['Attendance',
          'StudyHours',
          'AssignmentScore',
          'PreviousMarks']]
y = data['FinalMarks']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(predictions)
from sklearn.metrics import mean_absolute_error

error = mean_absolute_error(
    y_test,
    predictions
)

print("Error:", error)
new_student = [[90,4,85,80]]

result = model.predict(new_student)

print("Predicted Marks:", result[0])
if result[0] >= 85:
    print("Excellent")
elif result[0] >= 70:
    print("Good")
elif result[0] >= 50:
    print("Average")
else:
    print("Needs Improvement")
