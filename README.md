# Coast Guide: a place recommender for first-time visitors to Kenya's coast

**Live app:** https://coast-guide-lyuahup5vahxdyeukziafb.streamlit.app/
**Code:** https://github.com/djijah06/COAST-GUIDE

## Problem

Many Kenyans visiting the coast for the first time don't know which places suit their group. Information is scattered across social media, blogs and word of mouth, and it is hard to tell which beach, attraction or restaurant fits a family with young children, a group of friends or someone travelling alone.

## Who it is for

Local tourists who are new to the coastal region, including families with or without children, group travellers and individuals.

## What it does

A visitor types a question in plain language, such as "Which beach is best for toddlers in Nyali?" or "Where can our group of 10 eat Swahili food?". The app then:

1. Uses a trained text classifier to predict **what the visitor wants**: beach, history, wildlife, food or activity.
2. Uses a second classifier to predict **who is asking**: kids, groups, solo or unspecified.
3. Picks the best-matching places from a small database and shows up to 5 suggestions, with area, cost level and who each place suits.

It covers Nyali, Bamburi, Diani and Old Town. It does not handle bookings, live prices or itineraries, and it does not use a language model, so it can only suggest places that are in its database.

## Data

Both datasets are **synthetic**, meaning I wrote them as realistic samples:

- **34 place records** (name, area, type, who it suits, cost level, description). Costs and details are approximate and for demonstration only.
- **200 labelled visitor questions**, 40 per intent, including short, casual, misspelled and Swahili-mixed wording. Each question has an intent label and an audience label.

## Approach

1. **Prepare the data** in a spreadsheet and load it in a Colab notebook.
2. **Split** the questions 80/20 into training (160) and test (40) sets, stratified by intent, with a fixed random seed.
3. **Train two classifiers** that turn text into TF-IDF features (words plus short character patterns, which helps with typos and Swahili word variants) and use logistic regression.
4. **Compare model variants** with 5-fold cross-validation on the training set only, so the test set stayed unseen until the final result.
5. **Evaluate** once on the held-out test set.
6. **Match predictions to places** by filtering to the predicted intent, boosting places in any area named in the question, boosting places that suit the predicted audience, and ranking by description similarity.
7. **Deploy** as a Streamlit app. The app trains both classifiers at start-up using all 200 questions.

## Results

### Model comparison (5-fold cross-validation on training data, intent)

| Model | Mean accuracy |
|---|---|
| Words only (baseline) | 0.69 |
| Words + character patterns | 0.79 |
| Words + character patterns, stronger fit (C=10), chosen | 0.81 |

### Intent classifier (40 test questions)

**Accuracy: 0.725** (29 of 40). The first baseline model scored 0.65 on the same test set.

| Intent | Precision | Recall | F1 |
|---|---|---|---|
| activity | 0.75 | 0.75 | 0.75 |
| beach | 1.00 | 0.75 | 0.86 |
| food | 0.50 | 0.50 | 0.50 |
| history | 0.58 | 0.88 | 0.70 |
| wildlife | 1.00 | 0.75 | 0.86 |

![Intent confusion matrix](intent_confusion_matrix.png)

### Audience classifier (40 test questions)

**Accuracy: 0.80** (always guessing "unspecified" would score 0.50).

| Audience | Precision | Recall | F1 | Test questions |
|---|---|---|---|---|
| groups | 1.00 | 0.75 | 0.86 | 8 |
| kids | 0.33 | 0.67 | 0.44 | 3 |
| solo | 0.89 | 0.89 | 0.89 | 9 |
| unspecified | 0.84 | 0.80 | 0.82 | 20 |

![Audience confusion matrix](audience_confusion_matrix.png)

## What I learned

- Character patterns improved accuracy by about 10 percentage points over words alone, mostly by helping with typos and Swahili wording.
- Reading the mistakes was more useful than the accuracy number. Food questions that mentioned a landmark (for example "lunch near Fort Jesus") were often classified as history, because the place name carried more weight than the word "lunch".
- Keeping the test set untouched until the end gave an honest result, even though it was lower than the cross-validation score.

## Limitations

- **The data is synthetic and small.** The results show that the approach works, not how it would perform with real visitors. Place details and costs may be out of date or wrong.
- **The test set has only 40 questions**, so each question moves accuracy by 2.5 points. The audience result for "kids" rests on just 3 test questions and is only indicative.
- **Swahili and Swahili-English questions are the least reliable**, because they were a small part of the training data.
- **Food questions that mention a landmark** are often mistaken for history.
- **Some areas have few places of a given type.** For example, Diani has only one activity, so the app fills the rest of the list from other areas and says so.
- I looked at the test mistakes before deciding to try character patterns, so there may be a small amount of leakage into the final test score.
- The deployed app is trained on all 200 questions, so its exact performance was not measured separately.

## Run it yourself

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py`: the Streamlit app
- `questions.csv`: the 200 labelled questions
- `places.csv`: the 34 place records
- `requirements.txt`: Python packages
