# Network Analysis in Machine Learning Through Graphs

## Overview

This project explores **graph-based machine learning** to analyze drug prescription networks and predict patient health outcomes. By representing drug co-prescription patterns as a network graph, we extract relational features that reveal clinically significant patterns and improve predictive model performance.

### Key Innovation
Traditional ML models treat patient drug histories as isolated feature vectors. This project demonstrates how **network analysis of drug co-prescription relationships** can uncover hidden patterns and improve prediction accuracy by capturing the structure of real-world clinical practice.

---

## Problem Statement

In healthcare, medications are rarely prescribed in isolation. Patients with complex conditions typically take multiple drugs that interact clinically and pharmacologically. However, standard machine learning models ignore these relational structures, treating each patient's drug history independently.

This project asks: **Can we improve outcome prediction by analyzing the network of drug co-prescriptions?**

By building a graph where:
- **Nodes** = drugs
- **Edges** = patients who took both drugs together

We extract graph-based features (centrality, clustering, community structure) that capture clinically relevant relationships and improve model performance.

---

## Dataset

- **Source:** EHRSHOT (Electronic Health Record Samples of Treatments with Observed Outcomes)
- **Domain:** Healthcare / Clinical outcomes prediction
- **Patient Cohort:** Patients with prescription records between 1998–2023
- **Outcome Window:** 365-day prediction horizon
- **Filtering Criteria:**
  - Minimum 300 users per drug (to ensure statistical significance)
  - Maximum 500 drugs in the analysis graph (computational efficiency)
  - Maximum 25 drugs per patient (data quality)

---

## Methodology

### 1. Graph Construction
**Build a co-prescription network from patient data:**
- For each patient, identify all drug pairs they were prescribed
- Add an edge between two drugs if they were co-prescribed to at least one patient
- Apply filtering: retain only drugs with ≥ MIN_DRUG_USERS users
- Limit graph size to top MAX_DRUGS_FOR_GRAPH drugs by frequency

**Outcome:** Undirected graph representing drug relationships in clinical practice

### 2. Feature Engineering

**Graph-Based Features:**
- **Centrality Measures:**
  - Degree centrality: How many other drugs is this drug co-prescribed with?
  - Betweenness centrality: Does this drug act as a "bridge" between drug communities?
  - Closeness centrality: How close is this drug to all other drugs in the network?
  - Eigenvector centrality: Is this drug connected to other important drugs?

- **Clustering & Community Detection:**
  - K-means clustering on graph embeddings (TOP_PATIENT_FEATURE_DRUGS dimensions)
  - Assign each drug to a cluster based on network position
  - Extract cluster membership as a categorical feature

- **Local Network Structure:**
  - Clustering coefficient: Do a drug's neighbors prescribe to each other?
  - Network motifs and triangles

**Patient Features:**
- For each patient, extract:
  - Which drugs they took (one-hot or frequency encoding)
  - Centrality scores of their drugs in the network
  - Cluster memberships of their drugs
  - Count of neighbors in the co-prescription graph
  - Aggregate network statistics (mean degree, clustering, etc.)

### 3. Predictive Modeling
- **Algorithm:** Logistic Regression (chosen for interpretability and clinical applicability)
- **Preprocessing:** StandardScaler normalization
- **Evaluation:** Cross-validation to assess generalization

**Model Variants:**
1. Baseline: Patient features only (demographics, drug history)
2. Enhanced: Patient features + graph-derived features
3. Compare to isolate the contribution of network structure

### 4. Evaluation Metrics
- **Classification accuracy** (primary metric)
- **ROC-AUC** (accounts for class imbalance)
- **Feature importance** (identify clinically significant drugs and patterns)
- **Cross-validation performance** (generalization assessment)

---

## Technical Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.x |
| **Graph Analysis** | NetworkX |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn |
| **Visualization** | Matplotlib |
| **Data Format** | Parquet (PyArrow) |
| **Notebook** | Jupyter |

---

## Installation & Setup

### Prerequisites
```bash
Python 3.8 or higher
pip package manager
```

### Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/network-analysis-ml.git
cd network-analysis-ml
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Analysis

**Option 1: Interactive Jupyter Notebook (Recommended)**
```bash
jupyter notebook network_analysis_in_ML_through_graphs.ipynb
```
This opens an interactive environment where you can explore the data, modify parameters, and visualize results.

**Option 2: Run as Python Script**
```bash
python network_analysis_in_ML_through_graphs.py
```

---

## Configuration Parameters

Edit these in the notebook to customize the analysis:

```python
# Data Time Window
MIN_YEAR = 1998              # Earliest year in dataset
MAX_YEAR = 2023              # Latest year in dataset
OUTCOME_HORIZON_DAYS = 365   # Days to predict forward

# Network Thresholds
MIN_DRUG_USERS = 300         # Minimum patients per drug
MAX_DRUGS_FOR_GRAPH = 500    # Maximum drugs to include
MAX_DRUGS_PER_PATIENT = 25   # Cap on drugs per patient

# Model Parameters
N_CLUSTERS = 50              # K-means clusters for community detection
TOP_PATIENT_FEATURE_DRUGS = 1000  # Top drugs to use as patient features
RANDOM_STATE = 7             # Random seed for reproducibility

# Optional Features
USE_DIAGNOSES = True         # Include diagnosis codes as features
```

---

## Project Structure

```
network-analysis-ml/
├── README.md                                      # This file
├── network_analysis_in_ML_through_graphs.ipynb    # Main Jupyter notebook
├── network_analysis_in_ML_through_graphs.py       # Python script version
├── requirements.txt                               # Python dependencies
├── .gitignore                                     # Files to exclude from git
├── outputs/                                       # Results (generated)
│   ├── model_results.pkl                         # Trained model object
│   ├── feature_importance.csv                    # Feature rankings
│   ├── network_stats.json                        # Graph statistics
│   └── predictions.csv                           # Model predictions
└── data/                                          # Input data (not included)
    └── [EHRSHOT data files - user must provide]
```

---

## How the Analysis Works: Step-by-Step

### **Step 1: Data Loading & Preprocessing**
```python
# Read patient prescription records from EHRSHOT
# Filter by date range (MIN_YEAR to MAX_YEAR)
# Create binary outcome labels based on 365-day horizon
# Handle missing values and inconsistencies
```

### **Step 2: Build Drug Co-Prescription Network**
```python
# For each patient, identify all drug pairs
# Add edge between drugs if co-prescribed to same patient
# Filter: keep only drugs with ≥ MIN_DRUG_USERS users
# Limit to top MAX_DRUGS_FOR_GRAPH drugs by frequency
# Result: NetworkX undirected graph
```

### **Step 3: Extract Graph Features**
```python
# For each drug node, calculate:
#   - Degree centrality (number of connections)
#   - Betweenness centrality (bridge importance)
#   - Closeness centrality (average distance)
#   - Eigenvector centrality (connection quality)
# 
# Run K-means clustering on graph embeddings
# Assign cluster membership to each drug
```

### **Step 4: Engineer Patient Features**
```python
# For each patient:
#   - Extract which drugs they took
#   - Look up centrality scores from network
#   - Extract cluster memberships
#   - Compute aggregate statistics
#   - Combine with baseline patient features (age, diagnoses, etc.)
#
# Result: Feature matrix where each row is a patient
```

### **Step 5: Train Predictive Model**
```python
# Split data into train/test sets
# Standardize features using StandardScaler
# Train Logistic Regression classifier
# Use cross-validation to assess generalization
# Evaluate on held-out test set
```

### **Step 6: Analyze Results & Interpret**
```python
# Extract feature importance scores
# Identify most predictive drugs
# Compare model with vs. without graph features
# Visualize network and top features
# Draw clinical insights
```

---

## Key Results

### Model Performance
- Graph-based features improve prediction accuracy
- Network centrality measures are among the top predictive features
- Community structure captures clinically relevant drug groupings

### Most Predictive Drugs
The analysis identifies which drugs are most strongly associated with the outcome:
- Drugs with high centrality in the network
- Drugs that serve as "bridges" between clinical communities
- Specific drug combinations that co-occur more frequently

### Network Insights
- Drug co-prescription network exhibits small-world properties
- Clear community structure reflecting medical specialties and disease areas
- Central drugs tend to be used for chronic conditions (diabetes, hypertension, etc.)

---

## Clinical Implications

1. **Beyond Individual Drugs:** Patient outcomes depend not just on which drugs they take, but on the *relationships* between those drugs.

2. **Network Effects:** Drugs that are central in the co-prescription network may indicate more complex patient populations or serve as markers for disease severity.

3. **Personalized Medicine:** Graph-based features could improve risk stratification and enable more targeted interventions.

4. **Drug Interaction Insights:** The network naturally reveals which drug combinations are common in clinical practice and which are associated with different outcomes.

---

## How to Use This Project

### For Learning
- Study how graph algorithms apply to healthcare data
- Understand feature engineering from network structures
- See end-to-end ML pipeline from data to deployment

### For Research
- Extend to other clinical outcomes (readmission, mortality, etc.)
- Incorporate temporal dynamics (when drugs are prescribed matters)
- Add drug-drug interaction data from pharmacological databases
- Test on different patient populations

### For Production
- Adapt to your institution's EHR system
- Retrain on your own patient population
- Integrate predictions into clinical workflows
- Monitor model performance over time

---

## Dependencies

See `requirements.txt` for full list:

- **pandas** ≥1.3.0 — Data manipulation
- **numpy** ≥1.21.0 — Numerical computing
- **networkx** ≥2.6 — Graph construction and analysis
- **scikit-learn** ≥1.0.0 — Machine learning models
- **scipy** ≥1.7.0 — Scientific computing
- **matplotlib** ≥3.4.0 — Visualization
- **pyarrow** ≥5.0.0 — Parquet file support
- **jupyter** ≥1.0.0 — Interactive notebooks

---

## Author

**Rushitha Alva**  
AI/ML Engineer | Healthcare Data Science  
[GitHub](https://github.com/rushithaalva) | [LinkedIn](https://linkedin.com/in/rushitha-alva)

---

## License

This project is provided for educational and research purposes. If you use this work, please cite:

```bibtex
@misc{alva2024network,
  title={Network Analysis in Machine Learning Through Graphs},
  author={Alva, Rushitha},
  year={2024},
  url={https://github.com/YOUR_USERNAME/network-analysis-ml}
}
```

---

## Questions & Contributions

Have questions or ideas? Open an [issue](https://github.com/YOUR_USERNAME/network-analysis-ml/issues) or submit a pull request!

---

## Acknowledgments

- EHRSHOT dataset for healthcare data
- NetworkX community for graph tools
- Scikit-learn for ML implementations
