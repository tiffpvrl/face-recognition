README – Face Segmentation & Classification with PCA/Eigenfaces
STATSGR5293 Computer Vision HW2 Submitted by Tiffany Peverilla (tp2906)
========================================================================

---------
Overview:
---------
This project aims to first segment faces from pictures of Ariel Sharon using the 'haarcascade' template,
and then apply PCA to a dataset containing several people's faces, which was then used for classification.

-------------
Segmentation
-------------
The first step was to segment Ariel Sharon's faces from the pictures provided by the dataset.
To do this, I used the 'haarcascade_frontalface_default.xml' template with the following parameters:

Parameters:
1. minNeighbors=2
- Minimum number of neighboring candidate rectangles that must overlap and agree
on a detection for it to be considered a valid detection
- I chose 2 because most of the pictures did not seem too noisy (i.e. they only had his face on it),
so I was willing to take the risk for false positives, which I would offset by choosing the biggest face later on
2. minSize = (10,10)
- The minimum pixels for something to be considered a face
- Again, I chose a low number because most of the pictures were 256x256 so I was okay with false positives

The detectMultiScale function returns the coordinates for all the faces it detects in any given picture.
Since some of the pictures had multiple faces (not just Ariel Sharon's), just taking the first face would put me
at risk of cropping the picture to the other faces that were not my main subject's.
To account for this, I noticed that in the images where multiple faces were detected, Ariel Sharon's face would always
be the largest; so, I made it so that my code would only choose the largest face detected in the picture. 

------------------------------
PCA/Eigenfaces and Evaluation
------------------------------
After successfully segmenting Ariel Sharon's faces, I proceeded to build a face recognition system
using PCA (Principal Component Analysis) and eigenfaces.

Dataset Preparation:
-------------------
The dataset consisted of faces from 6 different people:
- Chris Evans
- Chris Hemsworth
- Scarlett Johansson
- Robert Downey Jr.
- Mark Ruffalo
- Ariel Sharon (segmented faces from Step 1)

All images were:
1. Converted to grayscale to reduce dimensionality and focus on structural features
2. Resized to 100x100 pixels to ensure consistency for PCA
3. Flattened into 1D vectors (10,000 features per image)

Train-Test Split:
----------------
The dataset was split using scikit-learn's train_test_split with:
(Required parameters from the homework guidelines)
1. test_size = 0.3 
2. random_state = 42 
Extra parameter:
3. stratify=y
- Makes sure each class is proportionally represented

PCA (Principal Component Analysis):
-----------------------------------
PCA was applied to reduce the high-dimensional face data (10,000 features) to a lower-dimensional
representation while preserving the most important variance in the data.

Parameters:
1. n_components = 150
- Retained 150 principal components (eigenfaces)
2. whiten = True
- Normalized the components to have unit variance, improving classifier performance
3. random_state = 42
- Ensures reproducibility

The eigenfaces represent the principal directions of variance in the face space. Each face can be
represented as a weighted combination of these eigenfaces.

Classification (SVM):
--------------------
A Support Vector Machine (SVM) with an RBF (Radial Basis Function) kernel was used for classification.

Parameters:
1. kernel = 'rbf'
- Non-linear kernel that can capture complex decision boundaries
2. class_weight = 'balanced'
- Automatically adjusts weights inversely proportional to class frequencies,
  helping with potential class imbalance
3. C = 10
- Regularization parameter controlling the trade-off between maximizing margin and minimizing
  classification error
4. gamma = 'scale'
- Kernel coefficient automatically set based on the number of features
5. random_state = 42

--------------------------
Problems and Improvements
--------------------------
1. Small Dataset
- Each person only had 50 segmented images, which provided limited diversity 
- This makes the model prone to overfitting. When visualizing the misclassifications, I found
multiple instances where Scarlett Johansson was classified as Ariel Sharon, presumably because of
similarities in the images' lighting and angles.
- Improvement would be to introduce more images to each person to account for various
differences in face positions, angles, shadows, lighting, colors, etc.

2. Face Preprocessing
- The images were all very different in terms of lighting, face alignment, etc; this could be improved by having
a more robust preprocessing phase that maybe includes histogram equalization and normalized pixel intensities

3. Lack of Cross Validation & Hyperparameter Tuning
- I just chose 150 for the PCA components, but it would be better if I had tried multiple components and used
the best hyperparameter.
- I also did not do cross validation with the train test split; The model would be better if multiple splits were tested
and something like k-fold cross validation was implemented.