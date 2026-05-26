# the hello_world of machine learning
from sklearn.datasets import fetch_openml
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import SGDClassifier
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
mnist.keys()
dict_keys =(['data', 'target', 'feature_names', 'DESCR', 'details', 'categories','url'])
X, y = mnist["data"], mnist["target"]
print(X.shape)
print(y.shape)
some_digit=X[0]
some_dig_image=some_digit.reshape(28,28)
plt.imshow(some_dig_image, cmap=mpl.cm.binary)
plt.axis("off")
plt.show()
y=y.astype(np.u.int8)
X_train, X_test, y_train, y_test = X[:60000], X[60000:], 
y[:60000], y[60000:]
# binary classifer , with this the model will only detect if the digit is 5 or not instead of detecting all 10 digits
y_train_5 = (y_train == 5)
y_test_5 = (y_test == 5) 
sgd_clf = SGDClassifier(random_state=42)
sgd_clf.fit(X_train, y_train_5)
print(sgd_clf.predict([some_digit]))
