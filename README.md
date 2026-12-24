# Hospital Readmission Risk

**[Open the live dashboard](https://mloqiii.github.io/hospital-readmission-risk/)**

If a hospital can only call some patients after they go home, who should it call first?

## Findings
- **11.4%** of 99,343 stays were followed by a readmission within 30 days
- Calling the 20% of patients at highest risk reaches **38%** of those who would return, against 20% when calling at random
- Past hospital stays matter most: 37.1% of patients with five or more in the past year returned, against 8.6% of those with none
- Predicted risks closely match actual rates in all ten risk groups

## Method
- Stays ending in death or hospice care are left out
- Data is split **by patient**, so nobody appears in both training and test data
- Logistic regression and gradient boosting are compared with 5-fold cross-validation, then scored on 24,795 unseen stays
- Race and gender are not used by the model, only to check whether some groups are missed more often

## Limits
Test AUC is **0.66**, which is modest: the model helps to order a call list but cannot say for certain who will return. The records are from US hospitals in 1999 to 2008. This is a portfolio project and not a medical tool.

## Run it
```bash
pip install -r requirements.txt
python analysis.py   # writes site/index.html
python -m pytest
```

Data: Strack et al. (2014), [Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository (CC BY 4.0).

**Muhammad Luqman** · [LinkedIn](https://linkedin.com/in/luqman-rose)
