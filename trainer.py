import pandas
import joblib
import numpy
from pandas.plotting import scatter_matrix
import matplotlib.pyplot as plt
from sklearn import model_selection
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"
names = ['sepal-length', 'sepal-width', 'petal-length', 'petal-width', 'class']
dataset = pandas.read_csv(url , names=names)
print()
print(dataset.describe())
numpyarray = numpy.asarray(dataset)
X = numpyarray[:,0:4]
Y = numpyarray[:,4]
validation_size = 0.20
seed = 7
X_train, X_validation, Y_train, Y_validation = model_selection.train_test_split(X, Y, test_size=validation_size, random_state=seed)

# Test options and evaluation metric
seed = 7
scoring = 'accuracy'

# Spot Check Algorithms
models = []
models.append(('LR', Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=200))])))
models.append(('LDA', Pipeline([('scaler', StandardScaler()), ('model', LinearDiscriminantAnalysis())])))
models.append(('KNN', Pipeline([('scaler', StandardScaler()), ('model', KNeighborsClassifier())])))
models.append(('CART', Pipeline([('scaler', StandardScaler()), ('model', DecisionTreeClassifier())])))
models.append(('NB', Pipeline([('scaler', StandardScaler()), ('model', GaussianNB())])))
models.append(('SVM', Pipeline([('scaler', StandardScaler()), ('model', SVC(probability=True, random_state=seed))])))

# Evaluate each model in turn
results = []
names = []
for name, model in models:
	kfold = model_selection.KFold(n_splits=10, shuffle=True, random_state=seed)
	cv_results = model_selection.cross_val_score(model, X_train, Y_train, cv=kfold, scoring=scoring)
	results.append(cv_results)
	names.append(name)
	msg = "%s: %f (%f)" % (name, cv_results.mean(), cv_results.std())
	print(msg)

# Train the final model with probability support for interpretability
final_model = Pipeline([
	('scaler', StandardScaler()),
	('svc', SVC(probability=True, random_state=seed))
])
final_model.fit(X_train, Y_train)
pred = final_model.predict(X_validation)
print(accuracy_score(Y_validation, pred))
print(confusion_matrix(Y_validation, pred))
print(classification_report(Y_validation, pred))

# Refit on the full dataset before exporting
final_model.fit(X, Y)
scaler = final_model.named_steps['scaler']
X_scaled = scaler.transform(X)
pca = PCA(n_components=2, random_state=seed)
pca_points = pca.fit_transform(X_scaled)

# Persist everything needed for the API to explain its predictions
artifact = {
	"model": final_model,
	"pca": pca,
	"pca_points": pca_points,
	"labels": Y.tolist(),
	"class_names": final_model.classes_.tolist(),
	"feature_names": names[:-1]
}
joblib.dump(artifact, "model.pkl")
print('Model dump SUCCESSFUL')

