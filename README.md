Fake Profile Detection Using Machine Learning

This project focuses on building a machine learning system capable of identifying fake or suspicious social media profiles using behavioral patterns, metadata features, and activity signals. The goal is to automate early detection and reduce the impact of bots, impersonation accounts, and spam profiles.

🔍 Key Features

Extracts behavioural and metadata-based features from profile data

Applies feature engineering (ratios, activity frequency, engagement anomalies)

Implements multiple ML classification models and selects the best performing one

Includes model evaluation and validation using industry-standard metrics

Visualizes patterns between real and fake user profiles

🧠 Tech Stack

Python

Scikit-learn

Pandas, NumPy

Matplotlib / Seaborn

Jupyter Notebook

📌 Dataset & Features

This project uses profile metadata and user behaviour signals such as:

Follower–following ratio

Posting frequency & activity patterns

Username/text patterns

Engagement spikes vs account age

Suspicious metadata anomalies

A total of 50+ engineered features were used during model development.

🚀 Model Pipeline

Data preprocessing & cleaning

Feature extraction + feature scaling

Model training (baseline → optimized model)

Hyperparameter tuning

Model evaluation & comparison

Visualization of classification patterns

📈 Results

Final model achieved ~85% accuracy after feature engineering and tuning

Demonstrated significant performance improvement over baseline classifiers

▶ How to Run
pip install -r requirements.txt
jupyter notebook


OR run script version:

python train.py

🔧 Future Improvements

Integrate text-based NLP features (bio, content style, sentiment)

Deploy as a web API for real-time screening

Train models on platform-specific behaviour (Instagram/Twitter/TikTok patterns)

📂 Project Structure
