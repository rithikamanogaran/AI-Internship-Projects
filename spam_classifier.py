from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Win a free phone",
    "Meeting at 10 AM",
    "Claim your prize",
    "Project submission tomorrow"
]

labels = ["spam", "ham", "spam", "ham"]

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

test_email = ["Congratulations! You won a prize"]

prediction = model.predict(
    vectorizer.transform(test_email)
)

print("EMAIL SPAM CLASSIFIER")
print("Prediction:", prediction[0])