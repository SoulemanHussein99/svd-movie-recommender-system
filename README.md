# Collaborative Filtering Movie Recommender (SVD)

A machine learning recommendation system that predicts user movie preferences using collaborative filtering with Singular Value Decomposition (SVD).  
The system recommends movies based on user behavior and ratings, and displays results using a Streamlit web interface with movie posters from TMDB API.

---

## Features

- Collaborative filtering recommendation system
- Matrix factorization using SVD (Surprise library)
- User-based movie recommendations
- TMDB API integration for movie posters
- Streamlit interactive UI
- Real-world rating dataset (MovieLens-style)

---

## How It Works

1. Load datasets:
   - movies_metadata.csv  
   - ratings_small.csv  
   - links.csv  

2. Preprocess data:
   - Clean movie IDs  
   - Merge datasets for mapping IDs → titles  

3. Train model:
   - Use Surprise SVD algorithm  
   - Train on (userId, movieId, rating)  

4. Prediction:
   - Predict ratings for unseen movies  
   - Sort by predicted rating  
   - Recommend top N movies  

---

## Model Details

- Algorithm: SVD (Singular Value Decomposition)
- Library: Surprise
- Epochs: 10
- Task: Collaborative Filtering

---

## Recommendation Logic

- Input: User ID  
- Process:
  - Iterate over all movies  
  - Predict rating for each movie  
  - Sort predictions  
  - Return top N movies  

---

## Movie Posters

Movie posters are fetched using TMDB API:

- Endpoint: `/search/movie`
- Fallback image if poster is missing

---

## Technologies Used

- Python
- Pandas
- Surprise (SVD)
- Scikit-learn (train-test split)
- Streamlit
- Requests (API calls)
