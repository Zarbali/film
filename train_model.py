import pandas as pd
from surprise import Dataset, Reader, SVD
import joblib

# Load MovieLens data
data = pd.read_csv('uploads/movie_lens_combined.csv')  # This is the combined MovieLens dataset

# Prepare data for Surprise
reader = Reader(rating_scale=(0.5, 5.0))
surprise_data = Dataset.load_from_df(data[['userId', 'movieId', 'rating']], reader)

# Train collaborative filtering model
trainset = surprise_data.build_full_trainset()
model = SVD()
model.fit(trainset)

# Save the model and data
joblib.dump(model, 'uploads/svd_model.pkl')
data.to_csv('uploads/movie_data_cleaned.csv', index=False)

print("Collaborative filtering model trained and saved.")
