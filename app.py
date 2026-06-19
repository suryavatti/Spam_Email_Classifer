import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("spam.csv", encoding='latin-1')

# Keep useful columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Convert labels into numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Inputs and outputs
X = df['message']
y = df['label']

# Convert text into numbers
cv = CountVectorizer()
X = cv.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# ------------------------------
# Custom Message Prediction
# ------------------------------

message = input("Enter a message: ")

# Convert message
data = cv.transform([message])

# Predict
prediction = model.predict(data)

# Output result
if prediction[0] == 1:
    print("This message is SPAM")
else:
    print("This message is NOT SPAM")