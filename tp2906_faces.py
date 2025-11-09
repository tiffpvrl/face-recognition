import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

#Load cascade classifier
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# STEP 1: Segmenting Ariel Sharon
def segment_ariel_sharon(folder):
    input_folder = folder
    output_folder = 'Faces/ariel_sharon'
    files = os.listdir(input_folder)
    
    ariel_raw_files = []
    for filename in files:
        if filename.lower().endswith('jpg'):
            ariel_raw_files.append(filename)
    
    for filename in ariel_raw_files:
        image_path = os.path.join(input_folder, filename)
        img = cv2.imread(image_path)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=2, minSize=(10, 10))

        # Crop image to the detected face
        if len(faces) > 0:
            # Pick the biggest face
            (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])

            # Crop the image using array slicing: image[y:y+h, x:x+w]
            cropped_face = img[y:y+h, x:x+w]

            base_number = int(os.path.splitext(filename)[0])
            new_filename = f"ariel_sharon{base_number +1}.png"
            
            # Save the cropped face as a new file
            output_path = os.path.join(output_folder, new_filename)
            cv2.imwrite(output_path, cropped_face)
            print(f"Cropped face saved to {output_path}")

# STEP 2: Loading images to train/test
def load_faces(folder, allowed_people):
    images = []
    labels = []
    label_names = []

    for label_idx, person_name in enumerate(allowed_people):
        person_folder = os.path.join(folder, person_name)
        label_names.append(person_name) #append each person's name into label_names array

        # Reading every image, converting to grayscale, resizing for PCA
        for filename in os.listdir(person_folder):
            if filename.lower().endswith('.png'):
                img_path = os.path.join(person_folder, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                # PCA requires consistency in size
                img = cv2.resize(img, (100,100))
                images.append(img.flatten())
                labels.append(label_idx)

    return np.array(images), np.array(labels), label_names

if __name__ == "__main__":
    # STEP 1: Segmenting Ariel Sharon's face first
    segment_ariel_sharon('Faces/ariel_sharon_raw')

    # STEP 2: Load Faces dataset into X, y and labels
    faces_dir = 'Faces'
    allowed_people = [
        'chris_evans',
        'chris_hemsworth',
        'scarlett_johansson',
        'robert_downey_jr',
        'mark_ruffalo',
        'ariel_sharon'
    ]
    X, y, label_names = load_faces(faces_dir, allowed_people)

    # STEP 3: Splitting dataset with required parameters
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # STEP 4: Applying PCA
    n_components = 150
    pca = PCA(n_components=n_components, whiten=True, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # STEP 5: Classifying
    clf = SVC(kernel='rbf', class_weight='balanced', C=10, gamma='scale', random_state=42)
    clf.fit(X_train_pca, y_train)

    # STEP 6: Evaluation
    y_pred = clf.predict(X_test_pca)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names))
    print("Accuracy:", accuracy_score(y_test, y_pred))