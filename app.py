# Web framework for handling routes and requests
from flask import Flask, request, render_template, redirect, url_for, flash
# Data processing
import pandas as pd
# Model saving and loading
import joblib
# Local database
import sqlite3
# Collaborative filtering library
from surprise import Dataset, Reader, SVD

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Required for flash messages


# Load trained recommendation model
model = joblib.load('uploads/svd_model.pkl')
# Load movie ratings dataset
data = pd.read_csv('uploads/movie_lens_combined.csv')

# Initialize SQLite database
def init_db():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()

    # Remove old table to avoid conflicts
    cursor.execute('DROP TABLE IF EXISTS recommendations')

    # Create table for storing recommendation history
    cursor.execute('''
        CREATE TABLE recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            userId INTEGER,
            recommendations TEXT
        )
    ''')

    conn.commit()
    conn.close()


# Create database on app start
init_db()


# Home page route
@app.route('/')
def home():
    return render_template('home.html')


# Generate recommendations
@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = request.form.get('user_id')  # Get user input

    # Validate input
    if not user_id or not user_id.isdigit():
        flash('Invalid User ID. Please enter a number.', 'danger')
        return redirect(url_for('home'))

    user_id = int(user_id)

    # Check if user exists in dataset
    if user_id not in data['userId'].unique():
        flash('User not found in dataset.', 'danger')
        return redirect(url_for('home'))

    # Get all movies and watched movies
    all_movie_ids = data['movieId'].unique()
    watched_movies = data[data['userId'] == user_id]['movieId'].unique()

    recommendations = []

    # Predict ratings for unseen movies
    for movie_id in set(all_movie_ids) - set(watched_movies):
        prediction = model.predict(user_id, movie_id)
        recommendations.append((movie_id, prediction.est))

    # Select top 5 highest-rated movies
    recommendations = sorted(
        recommendations, key=lambda x: x[1], reverse=True
    )[:5]

    # Get unique movie titles
    recommended_ids = [r[0] for r in recommendations]
    recommended_titles = (
        data[data['movieId'].isin(recommended_ids)]
        ['title']
        .drop_duplicates()
        .tolist()
    )

    # Save recommendations to database
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO recommendations (userId, recommendations) VALUES (?, ?)",
        (user_id, ', '.join(recommended_titles))
    )
    conn.commit()
    conn.close()

    # Show results on home page
    return render_template(
        'home.html',
        recommendations=recommended_titles,
        user_id=user_id
    )


# Show recommendation history
@app.route('/history')
def history():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()

    # Fetch all saved recommendations
    cursor.execute("SELECT * FROM recommendations")
    rows = cursor.fetchall()

    conn.close()
    return render_template('history.html', rows=rows)


# Upload new data and retrain model
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        file = request.files['file']

        if file:
            filepath = 'uploads/' + file.filename
            file.save(filepath)  # Save uploaded file

            # Load and merge new data
            new_data = pd.read_csv(filepath)
            global data, model
            data = pd.concat([data, new_data], ignore_index=True)
            data.to_csv('uploads/movie_data_cleaned.csv', index=False)

            # Retrain SVD model with updated dataset
            reader = Reader(rating_scale=(0.5, 5.0))
            surprise_data = Dataset.load_from_df(
                data[['userId', 'movieId', 'rating']],
                reader
            )
            trainset = surprise_data.build_full_trainset()

            model = SVD()
            model.fit(trainset)

            # Save updated model
            joblib.dump(model, 'uploads/svd_model.pkl')

            flash('New data uploaded and model retrained!', 'success')
            return redirect(url_for('upload'))

    return render_template('upload.html')


# Run Flask application
if __name__ == '__main__':
    app.run(debug=True)
