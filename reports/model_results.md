# Model results

Hand-labeled reviews: 435 (326 for training, 109 held out for testing).
Too rare to learn, folded into Other: Fraud & security (2).

| Approach | Accuracy | Macro F1 |
|---|---|---|
| Always guess the most common label | 28% | 0.06 |
| Keyword rules | 58% | 0.48 |
| Model (TF-IDF + logistic regression) | 73% | 0.57 |

5-fold cross-validation, macro F1: 0.62 (spread 0.53 to 0.75)

Macro F1 averages the score of every category equally, so a model can't look good
just by getting the common categories right.

## Per category (test set)

```
                      precision    recall  f1-score   support

Login & verification       0.73      0.77      0.75        31
  Crashes & slowness       0.70      0.73      0.71        22
Transfers & payments       0.55      0.60      0.57        10
    Customer support       1.00      0.67      0.80         3
        Fees & loans       0.00      0.00      0.00         3
   Features & design       1.00      0.40      0.57         5
              Praise       0.81      1.00      0.89        29
     Other / unclear       0.50      0.17      0.25         6

            accuracy                           0.73       109
           macro avg       0.66      0.54      0.57       109
        weighted avg       0.71      0.73      0.71       109
```
