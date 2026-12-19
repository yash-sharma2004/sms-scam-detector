# Email/SMS Spam Classifier

A small Streamlit app that takes a message or email and predicts whether it's spam or not. The model was trained in a Jupyter notebook using scikit-learn and NLTK.

## What it does

- Cleans incoming text by lowercasing, tokenizing, keeping alphanumeric tokens, removing English stopwords and punctuation, and stemming with `PorterStemmer`.
- Converts the cleaned text into a 3,000-feature TF-IDF vector using `vectorizer.pkl`.
- Predicts "Spam" or "Not Spam" in a basic Streamlit UI (`app.py`).
- Includes `sms-spam-detection.ipynb` for data cleaning, EDA, preprocessing, and comparing models (Naive Bayes variants, SVC, KNN, decision tree, logistic regression, random forest, AdaBoost, bagging, extra trees, gradient boosting, XGBoost, plus soft voting and stacking).

## Tech stack

Python, Streamlit, NLTK, and scikit-learn for the app. The notebook also imports pandas, NumPy, matplotlib, seaborn, wordcloud, and xgboost.

The dataset in `data/spam.csv` has 5,572 messages in `latin-1` encoding. After dropping three mostly empty columns and 403 duplicate rows, 5,169 messages remain (4,516 ham, 653 spam).

## Project structure

```text
sms scam detector/
├── app.py                     # Streamlit web app
├── sms-spam-detection.ipynb   # Cleaning, EDA, preprocessing, and training notebook
├── data/
│   └── spam.csv               # SMS spam dataset
├── model.pkl                  # Saved MultinomialNB classifier
├── vectorizer.pkl             # Fitted TfidfVectorizer (max_features=3000)
└── requirements.txt           # App dependencies
```

## Getting started

You'll need Python 3. The notebook metadata shows Python 3.13, and the pickle files were saved with scikit-learn 1.7.2 (loading them on a newer version prints a version warning, though regenerating them fixes that too).

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

`requirements.txt` currently has `sklearn` instead of `scikit-learn`, which fails to install the library on newer pip versions. Install the app packages directly instead:

```bash
pip install streamlit nltk scikit-learn
```

If you plan to run the notebook as well, install the extra packages it uses:

```bash
pip install numpy pandas matplotlib seaborn wordcloud xgboost jupyter
```

Then download the NLTK resources that `app.py` needs. The app doesn't download them automatically:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

There aren't any environment variables or API keys to set.

## Running it

```bash
streamlit run app.py
```

Paste a message into the text box and click "Predict" to see "Spam" or "Not Spam".

### Note on `model.pkl`

The current `model.pkl` in the repo is an unfitted `MultinomialNB` object (147 bytes), so clicking "Predict" will raise a `NotFittedError`. In the notebook, `mnb = MultinomialNB()` is re-initialized before `VotingClassifier` and `StackingClassifier`, and both clone estimators internally instead of fitting `mnb` in place before it gets pickled.

To get a working model, run `sms-spam-detection.ipynb` and call `mnb.fit(X_train, y_train)` right before the last non-empty code cell dumps `vectorizer.pkl` and `model.pkl`. On the notebook's 80/20 split (`random_state=2`), `MultinomialNB` reached about 97.1% accuracy and 1.0 precision.

## Contributing

If you fix something or find a bug, feel free to open an issue or send a PR.

TODO: Add a license file, dataset attribution, and repo/contact details if you publish this publicly.
