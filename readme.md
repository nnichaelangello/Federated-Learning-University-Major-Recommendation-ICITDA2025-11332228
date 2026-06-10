# Federated Learning for University Major Recommendation: A Privacy-Aware Approach for Educational Decision Support

## Authors

| Name | Affiliation | Email |
|---|---|---|
| Bernadus Anggo Seno Aji | Information Technology, Telkom University Surabaya Campus, Surabaya, Indonesia | bernadusanggosenoaji@telkomuniversity.ac.id |
| Yohanes Setiawan | Information Technology, Telkom University Surabaya Campus, Surabaya, Indonesia | yohanessetiawan@telkomuniversity.ac.id |
| Philip T. Daely | Information Technology, Telkom University Surabaya Campus, Surabaya, Indonesia | ptdaely@telkomuniversity.ac.id |
| Michael Angello Qadosy Riyadi | Information Technology, Telkom University Surabaya Campus, Surabaya, Indonesia | michaelangello@student.telkomuniversity.ac.id |
| Steven Andre Gonassis | Information Technology, Telkom University Surabaya Campus, Surabaya, Indonesia | stevengonassis@student.telkomuniversity.ac.id |
| Elsa Ajeng Pratiwi | Information Technology, Telkom University Surabaya Campus, Surabaya, Indonesia | elsajengg@student.telkomuniversity.ac.id |

---

## Abstract

Choosing a university major is a critical decision that significantly impacts students' academic and career trajectories. In Indonesia, a large proportion of students experience mismatches with their chosen majors, often due to limited understanding of personal interests and lack of access to relevant information prior to enrollment. This study introduces a privacy-preserving university major recommendation system based on Federated Learning (FL), addressing data sensitivity and inter-school heterogeneity. A dataset of 1,000 student records from five high schools, incorporating academic performance, personality profiles, and demographic features, was used to reflect Indonesia's educational diversity. Statistical tests confirmed varied data distributions across schools. Three machine learning models — Logistic Regression (LR), Multi-Layer Perceptron (MLP), and Stochastic Gradient Descent (SGD) — were evaluated over 100 training rounds. LR achieved the highest global accuracy (0.71) and F1-score (0.69), offering strong interpretability for educational counseling. The FL approach ensures compliance with Indonesia's Personal Data Protection Law (UU PDP 2022) by avoiding data centralization, demonstrating a scalable, ethical solution for educational support in developing regions.

**Keywords:** Federated Learning, University Major Recommendation, Privacy-Preserving, Non-IID Data, Heterogeneity

---

## 1. Background and Motivation

In Indonesia, 32.5% of the workforce experiences educational-occupational mismatches, largely attributable to inadequate career guidance and insufficient self-awareness during university major selection. This problem is especially pronounced among high school students, contributing to reduced academic motivation, poor outcomes, and frequent major switches. Complex national university admission processes — including Seleksi Bersama Masuk Perguruan Tinggi Negeri (SBMPTN) and Seleksi Nasional Masuk Perguruan Tinggi Negeri (SNMPTN) — further exacerbate these challenges, particularly in rural areas where access to professional counseling services is limited.

Data-driven recommendation systems that leverage academic records, psychometric profiles, and demographic information offer a promising avenue for delivering personalized major recommendations. However, centralized machine learning architectures raise significant privacy concerns under Indonesia's Personal Data Protection Law (UU PDP 2022), which mandates stringent safeguards for sensitive student data. Federated Learning (FL) emerges as a privacy-preserving alternative, enabling collaborative model training across distributed clients — such as individual schools — by sharing only model parameters rather than raw data. This approach is particularly well-suited to Indonesia's educational context, where inter-school heterogeneity driven by urban-rural disparities in academic quality and infrastructure complicates the deployment of data-driven systems.

---

## 2. Research Objectives and Contributions

This study proposes a novel FL-based university major recommendation system designed to deliver accurate, interpretable, and privacy-aware recommendations tailored to Indonesia's diverse educational landscape. The principal contributions of this work are:

1. A scalable federated learning framework compliant with UU PDP 2022, ensuring that sensitive student data is never centralized.
2. Robust handling of non-IID (non-independent and identically distributed) data across heterogeneous school environments.
3. Interpretable model recommendations based on Logistic Regression to support transparent and accountable educational counseling.

---

## 3. Dataset

A synthetic dataset of 1,000 student records was constructed to mirror the heterogeneity of Indonesian high schools, with 200 records per school (SMA 1–5). Each school contributes 150 training samples and 50 testing samples (a 75:25 split), with 13 uniform features across all institutions. The dataset captures:

- **Academic Performance:** Grade Point Average (GPA) ranging from 3.0 to 4.0, and subject scores in mathematics, English, and science (50–100).
- **Psychometric Profile:** Personality categories including Extrovert, Introvert, Thinking, and Feeling.
- **Demographics:** Gender, school origin, and age (16–20 years).
- **Additional Features:** Self-reported interest levels (scale 1–5) in coding, business, electrical engineering, logistics, and analytical ability.
- **Class Labels:** Eleven university majors: Digital Business, Informatics, Software Engineering, Data Science, Information Systems, Electrical Engineering, Industrial Engineering, Computer Engineering, Logistics Engineering, Telecommunications Engineering, and Information Technology.

The non-IID nature of the dataset was statistically validated. ANOVA revealed significant differences in mean academic scores across schools (F = 11.20, p = 5.11e-09), Levene's test indicated variance disparities (statistic = 2.78, p = 0.03), and a Chi-Square test confirmed varied major distributions across schools (statistic = 98.13, p = 8.63e-07).

| School | Total Samples | Training Data | Testing Data | Average Academic Score |
|--------|--------------|--------------|-------------|----------------------|
| SMA 1  | 200          | 150          | 50          | 52.0 ± 31.4          |
| SMA 2  | 200          | 150          | 50          | 59.2 ± 33.9          |
| SMA 3  | 200          | 150          | 50          | 62.0 ± 36.3          |
| SMA 4  | 200          | 150          | 50          | 57.2 ± 33.7          |
| SMA 5  | 200          | 150          | 50          | 63.8 ± 36.6          |

---

## 4. Methodology

### 4.1 Federated Learning Framework

The proposed system follows a decentralized federated learning workflow encompassing local model training, parameter aggregation, and global model updates. All raw data are retained locally at each school client. Only model parameters — weights and biases — are transmitted to a central aggregation server, thereby complying with data minimization principles under UU PDP 2022.

Experiments were implemented using Python 3.8 with Scikit-learn 1.0.2. The five high schools (SMA 1–5) were modeled as independent federated clients. The Federated Averaging (FedAvg) algorithm was employed to aggregate local model updates, with each client's contribution weighted proportionally to its local dataset size.

### 4.2 Machine Learning Models

Three classifiers were selected for comparative evaluation:

- **Logistic Regression (LR):** A linear model with L1/L2 regularization, chosen for its interpretability and rapid convergence. Its coefficient transparency is particularly valuable in educational counseling contexts.
- **Multi-Layer Perceptron (MLP):** A feedforward neural network capable of capturing complex non-linear relationships between features and major labels.
- **Stochastic Gradient Descent (SGD):** An iterative optimizer employing log-loss with L1/L2 penalties, selected for its scalability in distributed federated environments.

Hyperparameters for all models were optimized via random search over 100 training rounds using a fixed random seed (np.random.seed(42)) to ensure reproducibility.

### 4.3 Aggregation Process

The FedAvg aggregation computes the global model as a weighted average of local parameters. For LR and SGD models, the global weights and intercepts are computed as:

$$w_{\text{global}} = \sum_{k=1}^{K} \frac{n_k}{N} w_k, \quad b_{\text{global}} = \sum_{k=1}^{K} \frac{n_k}{N} b_k$$

For MLP, aggregation is applied independently to the weights and biases of each layer $l$:

$$w_{\text{global},l} = \sum_{k=1}^{K} \frac{n_k}{N} w_{k,l}, \quad b_{\text{global},l} = \sum_{k=1}^{K} \frac{n_k}{N} b_{k,l}$$

where $n_k$ denotes the local dataset size of client $k$ and $N = \sum_{k} n_k$ is the total combined dataset size.

---

## 5. Experimental Results

Model performance was evaluated using accuracy, precision, recall, and F1-score on local test sets of 50 samples per school, then averaged across all five clients. Results are reported for both the best global models (Table 1) and validated through 10-fold cross-validation (Table 2).

**Table 1. Average Performance Metrics for Best Global Models on Test Data (100 Rounds)**

| Model | Type   | Accuracy | Precision | Recall | F1-Score |
|-------|--------|----------|-----------|--------|----------|
| LR    | Local  | 0.73     | 0.74      | 0.73   | 0.72     |
| LR    | Global | 0.71     | 0.73      | 0.71   | 0.69     |
| MLP   | Local  | 0.72     | 0.71      | 0.72   | 0.70     |
| MLP   | Global | 0.69     | 0.70      | 0.69   | 0.67     |
| SGD   | Local  | 0.65     | 0.64      | 0.65   | 0.62     |
| SGD   | Global | 0.68     | 0.70      | 0.68   | 0.65     |

**Table 2. 10-Fold Cross-Validation Results for Global Models**

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| LR    | 0.7040   | 0.7133    | 0.7040 | 0.6888   |
| MLP   | 0.6800   | 0.6753    | 0.6800 | 0.6596   |
| SGD   | 0.6600   | 0.6292    | 0.6600 | 0.6207   |

---

## 6. Analysis and Discussion

The global Logistic Regression model achieved the highest performance with a test accuracy of 0.71 and an F1-score of 0.69, benefiting from L2 regularization and the lbfgs solver (C = 98.69). Its simplicity and stability enabled robust convergence despite heterogeneous data distributions, and its interpretable coefficients provide transparency for educational counselors seeking to understand the influence of features such as GPA or personality type.

The MLP model recorded a global accuracy of 0.69 and an F1-score of 0.67. Although capable of modeling non-linear relationships, its performance was constrained by small local dataset sizes and non-IID distributions. The SGD model achieved a global accuracy of 0.68 and F1-score of 0.65; notably, its global performance (0.68) exceeded its local counterpart (0.65), suggesting that weighted federated aggregation provided stabilizing benefits for this optimizer.

The moderate performance across all models reflects the inherent challenges of operating on a non-IID dataset with limited samples per school. In comparison to centralized approaches, the federated setting sacrifices a marginal degree of accuracy in exchange for compliance with privacy regulations. These trade-offs are considered acceptable given the regulatory and ethical imperatives of the Indonesian educational context. Future work may explore advanced federated techniques such as FedProx or data augmentation strategies to improve performance while preserving privacy guarantees.

---

## 7. Conclusion

This study presents a privacy-preserving university major recommendation system for Indonesia's diverse educational landscape, leveraging Federated Learning to comply with the Personal Data Protection Law (UU PDP 2022). By simulating five high schools as federated clients, the system addresses inter-school heterogeneity and the privacy limitations of centralized architectures. Among the three evaluated models, Logistic Regression achieved the highest global test accuracy of 0.71 and F1-score of 0.69. Statistical validation confirmed significant differences in academic score distributions and data variance across schools, affirming the suitability of the federated approach for non-IID educational data. This work establishes a foundation for scalable, privacy-focused artificial intelligence in education, with potential applicability to other developing regions subject to stringent data protection regulations.

---

## BibTeX — Repository

```bibtex
@misc{aji2025federatedlearningrepo,
  author       = {Bernadus Anggo Seno Aji and
                  Yohanes Setiawan and
                  Philip T. Daely and
                  Michael Angello Qadosy Riyadi and
                  Steven Andre Gonassis and
                  Elsa Ajeng Pratiwi},
  title        = {Federated Learning for University Major Recommendation:
                  A Privacy-Aware Approach for Educational Decision Support},
  year         = {2025},
  publisher    = {GitHub},
  howpublished = {\url{https://https://github.com/nnichaelangello/Federated-Learning-University-Major-Recommendation-ICITDA2025-11332228}}
}
```

## BibTeX — Conference Paper

```bibtex
@inproceedings{aji2025federatedlearning,
  author    = {Bernadus Anggo Seno Aji and
               Yohanes Setiawan and
               Philip T. Daely and
               Michael Angello Qadosy Riyadi and
               Steven Andre Gonassis and
               Elsa Ajeng Pratiwi},
  title     = {Federated Learning for University Major Recommendation:
               A Privacy-Aware Approach for Educational Decision Support},
  booktitle = {2025 10th International Conference on Information Technology
               and Digital Application (ICITDA)},
  year      = {2025},
  pages     = {1--6},
  address   = {Yogyakarta, Indonesia},
  publisher = {IEEE},
  doi       = {10.1109/ICITDA68167.2025.11332228}
}
```
