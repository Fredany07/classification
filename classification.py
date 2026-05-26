# the hello_world of machine learning
from sklearn.datasets import fetch_openml
import matplotlib as mpl
import matplotlib.pyplot as plt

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