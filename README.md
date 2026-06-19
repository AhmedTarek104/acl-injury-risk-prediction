# ACL Injury Risk Prediction — BSc Thesis

**The American University in Cairo | Department of Mathematics and Actuarial Science**
**Supervisor: Dr. Noha Youssef | Spring 2026**

## Overview
A three-model machine learning framework for ACL injury risk assessment in professional football players, combining physiological workload monitoring and biomechanical movement analysis into a unified clinical risk score.

## The Problem
ACL injuries are career-threatening — 9 to 12 months of rehabilitation, 20% re-injury rate within two years of return. Risk is multifactorial: it depends on training load, recovery state, movement quality, and injury history. No existing system combined both dimensions into one deployable score.

## Framework Architecture

| Model | Data | Best Result | Role |
|-------|------|-------------|------|
| Model 1 — Workload Branch | SoccerMon (36,550 player-days, 50 players) | RF ROC-AUC 0.964, Walk-forward CV 0.973 | Predicts 7-day injury risk from physiological load signals |
| Model 2 — Biomechanical Branch | SportsPose (261 clips, 24 subjects) | GB ROC-AUC 0.993, LOSO-CV 0.971 | Classifies movement risk from pose-derived joint features |
| Model 3 — Fusion Meta-Learner | 5,000 simulated profiles | LR ROC-AUC 0.928, CV 0.929 | Combines both branch scores into unified clinical risk index |

## Clinical Output
Four-tier risk score mapped to recommended actions:

| Tier | Action |
|------|--------|
| LOW | Routine monitoring |
| MODERATE | Increased attention and review |
| ELEVATED | Targeted intervention |
| CRITICAL | Full clinical assessment and load management |

## Key Technical Decisions
- **Model 1:** Random Forest for best discrimination (ROC-AUC 0.964), Gradient Boosting for deployment (68% precision, only 14 false positives vs 93 for RF)
- **Model 2:** Gradient Boosting achieved perfect recall (1.00) — identified all 15 high-risk biomechanical clips in test set
- **Model 3:** Simulated late-fusion prototype (Models 1 and 2 trained on separate datasets); optimal fusion weight α=0.50 (equal weighting)
- **Imbalance handling:** SMOTE applied within training folds only (66.9:1 imbalance in Model 1)
- **Validation:** Walk-forward CV (temporal), LOSO-CV (subject generalization), bootstrap AUC significance testing

## Feature Engineering
- **Model 1 (36 features):** Workload (ACWR, ATL, CTL28, strain, monotony), wellness (fatigue, stress, sleep, soreness, mood), missingness indicators, re-injury proximity (days_since_injury — strongest predictor)
- **Model 2 (33 features):** Knee flexion (left/right), valgus displacement, trunk lean, hip symmetry, angular velocity, critical-frame landing mechanics

## Stack
Python · scikit-learn · Random Forest · Gradient Boosting · Logistic Regression · SMOTE (imbalanced-learn) · SHAP · Gradio · SoccerMon · SportsPose · pandas · NumPy · matplotlib

## Repository Structure
```
acl-injury-risk-prediction/
├── Thesis_II_Full_Model.ipynb    # Full three-model notebook
├── ACL_Thesis_II_Full_Report.pdf # Complete thesis report
├── README.md
└── requirements.txt
```

## Results Summary

**Model 1 — Workload Branch**
```
Random Forest:      ROC-AUC 0.964 | PR-AUC 0.852 | Walk-forward CV 0.973
Gradient Boosting:  ROC-AUC 0.947 | PR-AUC 0.872 | Precision 0.68 (deployment model)
```

**Model 2 — Biomechanical Branch**
```
Gradient Boosting:  ROC-AUC 0.993 | PR-AUC 0.982 | Recall 1.00 | LOSO-CV 0.971
```

**Model 3 — Fusion Meta-Learner**
```
Logistic Regression: ROC-AUC 0.928 | PR-AUC 0.940 | CV 0.929 ± 0.008
```

## Limitations
- Model 1 predicts broad injury-risk windows, not confirmed ACL injuries specifically
- Model 2 uses biomechanical risk labels, not observed ACL outcomes
- Model 3 is a simulated prototype — paired multimodal athlete data not available
- Gradio demo is decision-support only, not a clinical diagnostic tool

## Future Work
- Collect paired workload + biomechanical records for the same athletes
- Validate Model 1 on external football workload datasets
- Build live dashboard: daily risk score, tier, top features, recommended action
- Prospective validation with sports medicine professionals

---
*Built as BSc Thesis II — Mathematics and Actuarial Science, AUC 2026*
*Supervised by Dr. Noha Youssef*
