import hwgwo as hwgw
import obj_function as obj
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np

fit, best_fitness = hwgw.HWGWO(obj.fitness_function, 0, 1, obj.num_features, 10, 100)
selected_features = np.where(fit>=0.5)[0]
print("selected features",selected_features)
fitness = obj.fitness_function(fit)

train_x = obj.train_x.iloc[:, selected_features]
test_x = obj.test_x.iloc[:, selected_features]

knn_classifier = KNeighborsClassifier(n_neighbors=7)
knn_classifier.fit(train_x, obj.train_y)

predicted = knn_classifier.predict(test_x)
accuracy = accuracy_score(obj.test_y, predicted)
    
print("HWGW-TC's Accuracy: ", accuracy)
print("HWGW-TC's Fitness", fitness)