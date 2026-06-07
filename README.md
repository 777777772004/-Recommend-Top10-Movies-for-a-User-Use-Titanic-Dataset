# 🎬 Movie Recommendation System

A machine learning-based recommendation engine that predicts the top 10 movies a user is most likely to enjoy using classification models and feature engineering.

## 📋 Overview

This project builds a **collaborative filtering system** using supervised learning to recommend movies to users. The system analyzes user ratings, movie characteristics, and genre preferences to predict which unseen movies a user will like.

**Dataset:** MovieLens database (includes movies, ratings, tags, and links)  
**Approach:** Supervised binary classification (like/dislike prediction)  
**Best Model:** Selected automatically based on ROC-AUC score

---

## 🎯 Project Goals

1. **Predict User Preferences** — Classify movies as "liked" (rating ≥ 3.5) or "disliked"
2. **Rank Recommendations** — Sort movies by probability of user satisfaction
3. **Compare Models** — Evaluate 5 ML algorithms and select the best performer
4. **Solve Cold-Start Problem** — Filter out sparse users and movies for better predictions

---

## 🔧 Tech Stack

- **Python 3.x**
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Models Evaluated:**
  - Logistic Regression
  - K-Nearest Neighbors (KNN)
  - Decision Tree Classifier
  - Random Forest Classifier
  - Support Vector Machine (SVM)

---

## 📊 Pipeline

### 1. **Data Cleaning**
- Check for missing values and duplicates
- Filter users with ≥ 20 ratings (cold-start problem)
- Filter movies with ≥ 10 ratings
- Create binary target: `liked = 1` if rating ≥ 3.5, else `0`

### 2. **Feature Engineering**
Extract features from three sources:

**User Features:**
- `user_avg_rating` — Average rating given by the user
- `user_num_ratings` — Number of movies the user has rated
- `user_{genre}` — User's average rating per genre

**Movie Features:**
- `movie_avg_rating` — Average rating received by the movie
- `movie_num_ratings` — Number of ratings the movie received
- `{genre}` — Binary genre indicators (Action, Comedy, Drama, etc.)

### 3. **Model Training & Evaluation**

**Train-Test Split:** 80-20 with stratification

**Metrics Tracked:**
| Metric | Purpose |
|--------|---------|
| **Accuracy** | Overall correctness |
| **Precision** | % of predicted "likes" that are correct |
| **Recall** | % of actual "likes" that are captured |
| **F1-Score** | Harmonic mean of precision & recall |
| **ROC-AUC** | Model's ability to distinguish classes (primary selector) |

**Visualizations:**
- Confusion Matrices (5 models side-by-side)
- ROC Curves with AUC scores
- Feature Importance plots

### 4. **Recommendation Engine**

For a given user:
1. Identify movies they haven't rated yet
2. Build feature vectors for each (user, unseen_movie) pair
3. Predict probability of "liking" each movie using the best model
4. Return top 10 sorted by predicted probability (descending)

---

## 🚀 Usage

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run the Notebook
```bash
jupyter notebook Recommend_Top_10_Movies_for_a_User_Use_Titanic_Dataset.ipynb
```

### Get Recommendations for a User
```python
# The recommendation function is called at the end of the notebook
# Change user_id to any valid user ID in the dataset

user_id = 1  # Example: User with ID 1
recommendations = recommend_top10(user_id, best_model, use_scaling=use_scaling, n=10)
print(recommendations)
```

**Output Format:**
```
    title                      genres              like_probability
0   Movie Title 1              Action|Adventure          0.85
1   Movie Title 2              Comedy|Romance           0.82
...
9   Movie Title 10             Drama|Thriller          0.71
```

---

## 📈 Model Comparison

The notebook compares 5 algorithms and displays:
- Performance metrics table (Accuracy, Precision, Recall, F1, ROC-AUC)
- ROC curves with AUC values
- Confusion matrices for all models
- Best model auto-selected by ROC-AUC

**Example Output:**
```
Best model: Random Forest (ROC-AUC = 0.876)
```

---

## 🔍 Key Features

✅ **Automated Model Selection** — Best model chosen by ROC-AUC without manual intervention  
✅ **Cold-Start Handling** — Filters sparse users/movies for cleaner data  
✅ **Probability Ranking** — Recommendations sorted by confidence score  
✅ **Feature Engineering** — Captures user behavior, movie quality, and genre preferences  
✅ **Comprehensive Evaluation** — Multiple metrics + visualizations for transparency  

---

## 📂 File Structure

```
.
├── README.md                          # This file
├── Recommend_Top_10_Movies...ipynb   # Main Jupyter notebook
├── movies.csv                         # Movie metadata (id, title, genres)
├── ratings.csv                        # User ratings (userId, movieId, rating)
├── tags.csv                           # User tags (userId, movieId, tag, timestamp)
└── links.csv                          # External links (imdbId, tmdbId)
```

---

## ⚙️ Configuration

Modify these parameters in the notebook to customize behavior:

```python
# Data filtering
rate_user = 20      # Minimum ratings per user
movies_rate = 10    # Minimum ratings per movie

# Recommendation
n = 10              # Number of recommendations to return

# Binary classification threshold
liked_threshold = 3.5  # Rating ≥ 3.5 = "liked"
```

---

## 📊 Results & Insights

**Dataset Summary (After Filtering):**
- Original ratings: ~100,000
- Filtered ratings: ~50,000 (example)
- Active users: ~300-500
- Popular movies: ~300-500
- Class balance: ~65% liked, ~35% disliked (approximate)

**Model Performance Range:**
- Accuracy: 70-85%
- ROC-AUC: 0.75-0.88 (varies by model)
- Best performer: Usually Random Forest or SVM

---

## 🎓 Learning Outcomes

By exploring this project, you'll understand:
- How collaborative filtering works in recommendation systems
- Feature engineering for user-item pairs
- Model selection and evaluation metrics
- Handling cold-start problems in recommendations
- ROC-AUC vs. Accuracy for imbalanced classifications
- Cross-validation and train-test splitting strategies

---

## 🚨 Limitations & Future Work

**Current Limitations:**
- Binary classification (liked/disliked) loses rating nuance
- No explicit content-based features (plot, director, cast)
- User behavior is static (no temporal dynamics)
- No real-time feedback loop

**Potential Improvements:**
- Multi-class classification (1-5 stars)
- Hybrid recommendation (collaborative + content-based)
- Deep learning models (neural collaborative filtering)
- Time-aware recommendations (user preferences change)
- Diversity in recommendations (avoid recommending similar movies)

---

## 💡 Example Workflow

```
User 123 wants movie recommendations
         ↓
Find movies User 123 hasn't rated (~300 unseen movies)
         ↓
Extract features for all (user, movie) pairs
         ↓
Predict probability of "liking" each movie using best model
         ↓
Sort by predicted probability (descending)
         ↓
Return Top 10 with highest probabilities
         ↓
Display: [Movie Title, Genre, Confidence Score]
```

---

## 📞 Contact & Support

For questions or improvements:
- Open an issue on GitHub
- Submit a pull request
- Check the notebook's inline comments for more details

---

## 📄 License

This project is open source and available under the MIT License.

---

## 🙏 Acknowledgments

- **MovieLens Dataset:** Provided by GroupLens Research
- **Scikit-learn:** For comprehensive ML tools
- **Community:** For feedback and contributions

---

**Happy Recommending! 🎬✨**
