Process:
1. model_train.py is used to train the filter and save it to a text file.
2. feature_extraction.py reads the saved filter, trains the dictionary, and extracts features from the training and test sets, saving the extracted features to a text file.
3. SVM.py classifies the extracted features.

The CWRU folder provides a training set and a test set for evaluation purposes.