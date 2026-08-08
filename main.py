import os
import pickle
import cv2
import numpy as np

from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.metrics.pairwise import cosine_similarity


# Load ResNet50 as feature extractor
model = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)


def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)

    return np.expand_dims(img, axis=0)


def extract_features(image_path):
    img = preprocess_image(image_path)
    features = model.predict(img, verbose=0)

    return features.flatten()


# Build feature database
dataset_folder = "dataset"

features_list = []
image_paths = []

print("Extracting image features...")

for file in os.listdir(dataset_folder):

    path = os.path.join(dataset_folder, file)

    if file.lower().endswith((".jpg", ".jpeg", ".png")):

        try:
            features = extract_features(path)

            features_list.append(features)
            image_paths.append(path)

            print("Processed:", file)

        except Exception as e:
            print("Skipped:", file, "-", e)


features_list = np.array(features_list)

# Save feature database
with open("features.pkl", "wb") as f:
    pickle.dump((features_list, image_paths), f)

print("\nFeature database created successfully!")
print("Total images:", len(image_paths))


# Similarity search
def find_similar(query_image, top_k=5):

    query_features = extract_features(query_image)

    similarities = cosine_similarity(
        [query_features],
        features_list
    )[0]

    indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in indices:
        results.append(
            (image_paths[index], similarities[index])
        )

    return results


# Test query image
query_image = "query.jpg"

print("\nSearching for similar images...")

results = find_similar(query_image, top_k=5)

print("\nTop Similar Images:")

for image_path, score in results:
    print(
        f"{image_path} -> "
        f"{score:.4f}"
    )