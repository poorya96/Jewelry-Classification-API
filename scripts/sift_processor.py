#!/usr/bin/env python
# coding: utf-8

# # Image Similarity Data Preparation Script

# In[1]:


import os
import pandas as pd
import cv2
import numpy as np

# Path to the folder containing images
image_folder = "Source_images"

# List all image files in the folder
image_paths = {img: os.path.join(image_folder, img) for img in os.listdir(image_folder)}

# Read CSV file containing similarity labels and classes
df = pd.read_csv("image_similarity_labels.csv")

# Replace image names with their full paths
df["Image1"] = df["Image1"].map(image_paths)
df["Image2"] = df["Image2"].map(image_paths)

# Drop rows where paths were not found
df.dropna(inplace=True)

print(f"Total image pairs: {len(df)}")


# # SIFT-Based Image Similarity Computation

# In[3]:


# Initialize CPU-based SIFT detector (from opencv-contrib)
sift = cv2.SIFT_create()

# Function to extract SIFT descriptors
def extract_sift_descriptors(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    keypoints, descriptors = sift.detectAndCompute(img, None)
    return descriptors

# Compute SIFT descriptors for all images in the dataset
sift_database = {}

for img_name, img_path in image_paths.items():
    descriptors = extract_sift_descriptors(img_path)
    if descriptors is not None:
        sift_database[img_name] = descriptors

# Save descriptors for future use
np.save("sift_database.npy", sift_database)

# Function to compute similarity using SIFT + FLANN Matcher
def compute_sift_similarity(img1_path, img2_path):
    des1 = extract_sift_descriptors(img1_path)
    des2 = extract_sift_descriptors(img2_path)

    if des1 is None or des2 is None:
        return 0  # No descriptors found, similarity is 0

    # FLANN-based matcher parameters
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # Match descriptors using kNN
    matches = flann.knnMatch(des1, des2, k=2)

    # Apply ratio test (Lowe's ratio test)
    good_matches = [m for m, n in matches if m.distance < 0.7 * n.distance]

    # Similarity score based on number of good matches
    return len(good_matches)

# Compute similarity for all image pairs in the dataset
df["Computed_Similarity"] = df.apply(lambda row: compute_sift_similarity(row["Image1"], row["Image2"]), axis=1)

print(df.head())


# # SIFT-Based Image Similarity Search and PDF Report Generation

# In[4]:


import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.backends.backend_pdf import PdfPages

# Function to extract SIFT descriptors
def extract_sift_descriptors(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(img, None)
    return descriptors

# Load precomputed SIFT database
sift_database = np.load("sift_database.npy", allow_pickle=True).item()

# Function to find top 5 similar images and calculate similarity percentage
def find_top_5_similar(query_image_path, threshold_percentage=70):
    query_des = extract_sift_descriptors(query_image_path)
    if query_des is None:
        print(f"No keypoints detected in {query_image_path}")
        return []

    similarities = []
    
    # FLANN-based matcher
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    for img_name, stored_des in sift_database.items():
        matches = flann.knnMatch(query_des, stored_des, k=2)
        good_matches = [m for m, n in matches if m.distance < (threshold_percentage / 100) * n.distance]
        similarities.append((img_name, len(good_matches)))  

    if not similarities:
        return []

    # Sort by number of good matches
    similarities.sort(key=lambda x: x[1], reverse=True)

    # Normalize similarity scores to percentages
    max_matches = similarities[0][1] if similarities else 1
    similarities = [(img_name, round((matches / max_matches) * 100, 2)) for img_name, matches in similarities[:5]]

    return similarities

# Function to display images and save to PDF
def show_images(query_image_path, top_5, image_folder, pdf):
    try:
        query_image = Image.open(query_image_path).convert("RGBA")
        similar_images = [Image.open(os.path.join(image_folder, img_name)).convert("RGBA") for img_name, _ in top_5]
        scores = [score for _, score in top_5]
        query_image_name = os.path.basename(query_image_path)
        
        fig, axes = plt.subplots(2, 6, figsize=(15, 5), gridspec_kw={'height_ratios': [4, 1]})
        
        axes[0, 0].imshow(query_image)
        axes[0, 0].set_title("Query Image")
        axes[0, 0].axis("off")
        
        axes[1, 0].text(0.5, 0.5, query_image_name, fontsize=12, ha='center', va='center')
        axes[1, 0].axis("off")
        
        for i, img in enumerate(similar_images):
            axes[0, i + 1].imshow(img)
            axes[0, i + 1].set_title(f"Match {i+1}")
            axes[0, i + 1].axis("off")
            axes[1, i + 1].text(0.5, 0.5, f"{scores[i]:.2f}%", fontsize=12, ha='center', va='center')
            axes[1, i + 1].axis("off")
        
        pdf.savefig(fig)  # Save figure to PDF
        plt.close(fig)  # Close to free memory
    except Exception as e:
        print(f"Error displaying images: {e}")

# Function to process all test images and save results to a PDF
def process_test_images(test_folder, output_pdf, image_folder):
    test_images = [img for img in os.listdir(test_folder) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    with PdfPages(output_pdf) as pdf:
        for test_image in test_images:
            test_image_path = os.path.join(test_folder, test_image)
            top_5 = find_top_5_similar(test_image_path)
            if top_5:
                show_images(test_image_path, top_5, image_folder, pdf)

    print(f"Results saved to {output_pdf}")

# Example usage
test_folder = "Test_images"  # Folder containing test images
image_folder = "Source_images"  # Folder where similar images are stored
output_pdf = "similarity_results.pdf"
process_test_images(test_folder, output_pdf, image_folder)

