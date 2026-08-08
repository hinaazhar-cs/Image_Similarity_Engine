# Image Similarity Search Engine

## Task 18 – AI Internship

This project is an Image Similarity Search Engine that finds visually similar images based on a query image.

## Objective

The system uses a pretrained ResNet50 model to extract image features and compares those features using cosine similarity. It then returns the top similar images from the dataset.

## Technologies Used

* Python
* TensorFlow
* ResNet50
* OpenCV
* NumPy
* Scikit-learn
* PIL

## How It Works

1. Images are stored in the dataset folder.
2. ResNet50 is used as a feature extractor.
3. Features are extracted from each image.
4. The extracted features are stored in a feature database.
5. A query image is given to the system.
6. Cosine similarity is used to compare the query image with dataset images.
7. The top 5 most similar images are displayed with similarity scores.

## Project Structure


Image_Similarity_Engine/
│── dataset/
│   ├── 0.jpg
│   ├── 1.jpg
│   ├── ...
│── query.jpg
│── main.py
│── features.pkl
│── README.md


## Installation

Install the required libraries:


pip install tensorflow numpy opencv-python scikit-learn pillow

## Run the Project

Run the following command:


py -3.12 main.py


The program extracts features from the dataset and then searches for images similar to `query.jpg`.

## Example Output


Feature database created successfully!
Total images: 45

Searching for similar images...

Top Similar Images:
dataset\0.jpg -> 1.0000
dataset\23.jpg -> 0.5504
dataset\10013.jpg -> 0.5302
dataset\9.jpg -> 0.5235
dataset\10010.jpg -> 0.4767


## Features

* Deep learning based feature extraction
* Uses pretrained ResNet50
* Cosine similarity based image comparison
* Returns Top-5 similar images
* Supports image-based similarity search

## Conclusion

This project demonstrates how deep learning features can be used to build an image similarity search system. The system converts images into feature vectors and finds visually similar images using cosine similarity.
