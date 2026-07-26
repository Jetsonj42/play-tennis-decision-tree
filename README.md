# Play Tennis Prediction using Decision Tree

## Overview

This project predicts whether a tennis match should be played based on weather conditions using a Decision Tree Classifier.

The model is trained using the Play Tennis dataset and uses the Entropy criterion (ID3 concept).

---

## Features

- Data Cleaning
- Missing Value Handling
- Label Encoding
- Decision Tree Classification
- User Input Prediction

---

## Dataset Attributes

- Outlook
- Temperature
- Humidity
- Wind

Target Variable:

- Play (Yes / No)

---

## Technologies Used

- Python
- Pandas
- Scikit-learn

---

## Installation

```bash
git clone https://github.com/yourusername/play-tennis-decision-tree.git

cd play-tennis-decision-tree

pip install -r requirements.txt

python src/play_tennis.py
```

---

## Sample Input

```
Outlook: Sunny
Temperature: Hot
Humidity: High
Wind: Weak
```

### Sample Output

```
Prediction

Yes! You can Play Tennis.
```

---

## Algorithm

Decision Tree Classifier

Criterion:
- Entropy

---

## Project Structure

```
play-tennis-decision-tree/
│
├── data/
├── src/
├── screenshots/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Author

Jetson J

B.Tech Artificial Intelligence & Machine Learning
