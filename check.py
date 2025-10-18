import pandas as pd
import tqdm

import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn import linear_model

from dmia.classifiers import LogisticRegression
from dmia.gradient_check import *

train_df = pd.read_csv('./data/train.csv')
train_df.Prediction.value_counts(normalize=True)
print(f"shape = {train_df.shape}")
print(f"data head:\n{train_df.head()}\n")
print(f"data tail:\n{train_df.tail()}\n")

review_summaries = train_df['Reviews_Summary'].to_list()
review_summaries = [l.lower() for l in review_summaries]
print(f"review_summaries[:5] = {review_summaries[:5]}")

vectorizer = TfidfVectorizer()
tfidfed = vectorizer.fit_transform(review_summaries)

X = tfidfed
y = train_df.Prediction.values
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)

X_train_sample = X_train[:10000]
y_train_sample = y_train[:10000]

clf = LogisticRegression()
clf.w = np.random.randn(X_train_sample.shape[1] + 1) * 2
loss, grad = clf.loss(LogisticRegression.append_biases(X_train_sample), y_train_sample, 0.0)

# Numerically compute the gradient along several randomly chosen dimensions, and
# compare them with your analytically computed gradient. The numbers should match
# almost exactly along all dimensions.
f = lambda w: clf.loss(LogisticRegression.append_biases(X_train_sample), y_train_sample, 0.0)[0]
grad_numerical = grad_check_sparse(f, clf.w, grad, 10)

train_scores = []
test_scores = []
num_iters = 1000

for i in tqdm.trange(num_iters):
    # Сделайте один шаг градиентного спуска с помощью num_iters=1
    clf.train(X_train, y_train, learning_rate=1.0, num_iters=1, batch_size=256, reg=1e-3)
    train_scores.append(accuracy_score(y_train, clf.predict(X_train)))
    test_scores.append(accuracy_score(y_test, clf.predict(X_test)))

print("Train f1-score = %.3f" % accuracy_score(y_train, clf.predict(X_train)))
print("Test f1-score = %.3f" % accuracy_score(y_test, clf.predict(X_test)))

plt.figure(figsize=(10, 8))
plt.plot(train_scores, 'r', test_scores, 'b')
plt.savefig("plot.png")

# Обучите модель
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(review_summaries)
y = train_df.Prediction.values
clf = LogisticRegression()
clf.train(X, y, verbose=True, learning_rate=1.0, num_iters=1000, batch_size=256, reg=1e-3)
# Получите индексы фичей
pos_features = np.argsort(clf.w)[-5:]
neg_features = np.argsort(clf.w)[:5]
# Выведите слова
fnames = vectorizer.get_feature_names_out()
print(f"\npositive features: {[fnames[p] for p in pos_features]}")
print(f"negative features: {[fnames[n] for n in neg_features]}\n")

clf2 = linear_model.SGDClassifier(max_iter=1000, random_state=42, loss="log_loss", penalty="l2",
                                  alpha=1e-3, eta0=1.0, learning_rate="constant")
clf2.fit(X_train, y_train)
print("\nlinear_model.SGDClassifier():\n")
print(f"Train accuracy = {accuracy_score(y_train, clf2.predict(X_train))}")
print(f"Test accuracy = {accuracy_score(y_test, clf2.predict(X_test))}")
