# SMS Scam Detector

A Streamlit app that classifies SMS messages and emails as spam or not spam. It includes a main prediction page, a testing dashboard for checking real messages against actual labels, and the notebook used to train the model.

## Features

- Main classifier page (`app.py`) that cleans text (lowercasing, tokenizing, keeping alphanumeric tokens, removing English stopwords and punctuation, Porter stemming), runs it through a 3,000-feature TF-IDF vectorizer, and predicts Spam or Not Spam.
- Testing dashboard (`pages/Testing_Dashboard.py`) where you can test new messages, see prediction confidence, record the actual label, and track accuracy, precision, recall, F1 score, and a confusion matrix during your session.
- CSV export of your saved test history (`sms_testing_report.csv`) from the dashboard.
- Training notebook (`sms-spam-detection.ipynb`) covering data cleaning, EDA, text preprocessing, and comparisons across Naive Bayes variants, SVC, KNN, decision tree, logistic regression, random forest, AdaBoost, bagging, extra trees, gradient boosting, XGBoost, soft voting, and stacking.

## Tech stack

Python, Streamlit, scikit-learn, and NLTK for the app (`joblib` is also in `requirements.txt`, and `pages/Testing_Dashboard.py` uses pandas and NumPy). The notebook adds matplotlib, seaborn, wordcloud, and xgboost.

The dataset (`data/spam.csv`) is `latin-1` encoded and starts with 5,572 messages. After dropping three mostly empty columns and 403 duplicates, 5,169 remain (4,516 ham, 653 spam). On the notebook's 80/20 split (`random_state=2`), the `MultinomialNB` model hit 97.1% accuracy and 1.0 precision.

## Project structure

```text
sms-scam-detector/
├── app.py                     # Main Streamlit classifier page
├── pages/
│   └── Testing_Dashboard.py   # Multi-page Streamlit testing dashboard
├── data/
│   └── spam.csv               # SMS spam dataset
├── sms-spam-detection.ipynb   # Cleaning, EDA, preprocessing, and training notebook
├── model.pkl                  # Fitted MultinomialNB model
├── vectorizer.pkl             # Fitted TfidfVectorizer (max_features=3000)
├── requirements.txt           # App dependencies
└── README.md
```

## Getting started

You'll need Python 3. The notebook metadata shows Python 3.13, and both `.pkl` files were saved with scikit-learn 1.7.2. If you run with a newer scikit-learn version you'll get a version warning when loading them.

Clone the repo and set up a virtual environment:

```bash
git clone https://github.com/yash-sharma2004/sms-scam-detector.git
cd sms-scam-detector
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

Install the app dependencies:

```bash
pip install -r requirements.txt
```

If you want to run `sms-spam-detection.ipynb` too, install the extra notebook libraries:

```bash
pip install numpy pandas matplotlib seaborn wordcloud xgboost jupyter
```

No environment variables or API keys are required. The app downloads NLTK's `punkt`, `punkt_tab`, and `stopwords` data automatically when it starts, so you just need an internet connection on the first run.

## Usage

Start the Streamlit app:

```bash
streamlit run app.py
```

The main page lets you paste a message and click "Predict". To track your own test cases, open **Testing Dashboard** from the Streamlit sidebar:

1. Paste an SMS and click "Predict SMS" to see the label and confidence score.
2. Pick the actual label ("Spam" or "Not Spam") and click "Save Test Result".
3. Once you have saved results, the page shows metrics, a confusion matrix, the history table, and a "Download Testing Report" button.

Test history is stored in `st.session_state`, so it clears if you refresh or close the session.

## Contributing

Bug reports and PRs are welcome on [GitHub](https://github.com/yash-sharma2004/sms-scam-detector).

TODO: Add a license file and a source link for `data/spam.csv` if you want to credit the dataset.
