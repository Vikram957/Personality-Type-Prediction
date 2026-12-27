# Personality Type Prediction Using Machine Learning

A Machine Learning web application that predicts personality categories based on user behavioral preferences using **Logistic Regression** and **Streamlit**.

## Project Overview

The Personality Type Prediction project is designed to predict whether a person is an **Ambivert, Extrovert, or Introvert** based on different behavioral characteristics and lifestyle preferences.

The project uses a trained Logistic Regression classification model and a Streamlit-based interactive interface where users can provide their inputs and get a prediction.

## Objectives

- Build a Machine Learning classification model.
- Understand and implement Logistic Regression.
- Apply feature scaling using StandardScaler.
- Predict personality categories based on behavioral features.
- Develop an interactive web application using Streamlit.

## Personality Categories

The model predicts three personality categories:

| Class | Personality Type |
|---|---|
| 0 | Ambivert |
| 1 | Extrovert |
| 2 | Introvert |

## Features

- Interactive Streamlit web interface.
- 26 behavioral input features.
- Personality prediction using Logistic Regression.
- Feature scaling using StandardScaler.
- Prediction confidence and class probabilities.
- Organized input sections for easier user interaction.

## Input Features

The application uses 26 input features grouped into four categories.

**1. Social Behavior**
- Social Energy
- Alone Time Preference
- Talkativeness
- Group Comfort
- Party Liking
- Listening Skill
- Empathy
- Friendliness
- Public Speaking Comfort
- Online Social Usage

**2. Thinking & Decision Making**
- Deep Reflection
- Organization
- Leadership
- Risk Taking
- Curiosity
- Decision Speed
- Planning

**3. Lifestyle & Interests**
- Routine Preference
- Excitement Seeking
- Spontaneity
- Adventurousness
- Reading Habit
- Sports Interest
- Travel Desire
- Gadget Usage

**4. Work Preferences**
- Work Style Collaborative

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib & Seaborn | Data visualization and EDA |
| Scikit-learn | Machine Learning |
| Logistic Regression | Classification algorithm |
| StandardScaler | Feature scaling |
| Joblib | Saving and loading trained models |
| Streamlit | Web application development |

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection
5. Train-Test Split
6. Feature Scaling using StandardScaler
7. Model Training using Logistic Regression
8. Model Evaluation
9. Model Saving using Joblib
10. Deployment through Streamlit

## Project Structure

```text
Personality-Type-Prediction/
│
├── app.py
├── personality_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    └── app_screenshot.png
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Vikram957/Personality-Type-Prediction.git
```

**2. Navigate to the project directory**

```bash
cd Personality-Type-Prediction
```

**3. Install the required dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Model Files

The project includes two saved model-related files:

- `personality_model.pkl` – Trained Logistic Regression model.
- `scaler.pkl` – Fitted StandardScaler used for feature scaling.

These files are loaded by the Streamlit application to generate predictions.

## Application Preview

Add screenshots of your Streamlit application here.

![Personality Prediction Application](personality_pred_project/personality_Github.png)
![Personality Prediction Application](personality_pred_project/personality2.png)

## Future Improvements

- Improve model performance through hyperparameter tuning.
- Experiment with other classification algorithms.
- Add more data visualizations.
- Deploy the application online.
- Improve the user interface and user experience.

## Disclaimer

This project is developed for educational purposes. Personality predictions are based on patterns in the dataset and should not be considered a scientifically validated psychological assessment.

## Author

**Vikram Singh**

B.Tech Computer Science Student

GitHub: [Vikram957](https://github.com/Vikram957)

---

If you find this project interesting, feel free to explore the repository and share your feedback.

**Thank you for visiting!**
