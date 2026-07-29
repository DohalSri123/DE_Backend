# Intelligent Automated Data Preprocessing System — Backend

The backend of the **Intelligent Automated Data Preprocessing System** is a Django REST Framework application that provides APIs for uploading, analyzing, preprocessing, transforming, and downloading tabular datasets.

The system is designed to reduce the manual effort involved in preparing datasets for machine learning by providing automated data preprocessing operations and an intelligent rule-based preprocessing recommendation engine.

The backend works together with a React + Vite frontend to provide a complete end-to-end data preprocessing platform.

---

## 🎥 Project Demonstration

Click the thumbnail below to watch the full project demo:

[![Intelligent Automated Data Preprocessing System — Project Demo](https://img.youtube.com/vi/VishvIFsGqY/maxresdefault.jpg)](https://youtu.be/VishvIFsGqY)

▶️ **Watch the complete project demonstration:** [https://youtu.be/VishvIFsGqY](https://youtu.be/VishvIFsGqY)

---

## 🖥️ Frontend Repository

The frontend is developed separately using React, Vite, and Tailwind CSS.

> ### 🎨 [**Frontend Repository →**](https://github.com/DohalSri123/DE_Frontend.git)
> **Repo:** [https://github.com/DohalSri123/DE_Frontend.git](https://github.com/DohalSri123/DE_Frontend.git)

---

# 📌 Project Overview

Preparing a dataset for machine learning normally requires several manual operations such as:

- Identifying missing values
- Removing duplicate records
- Detecting outliers
- Converting data types
- Encoding categorical variables
- Scaling numerical features
- Selecting useful features
- Creating additional features
- Extracting useful information from datetime columns

Performing these operations manually can be time-consuming, especially when working with different datasets.

This backend provides REST APIs that allow the frontend to communicate with the data processing engine and perform these operations programmatically.

The backend also includes an **Intelligent Preprocessing Agent** that analyzes dataset characteristics and generates preprocessing recommendations based on predefined data-driven rules.

---

# 🏗️ Backend Architecture

The overall application follows a frontend-backend architecture:

```text
                    User
                     │
                     ▼
             React Frontend
          React + Vite + Tailwind
                     │
                     │ HTTP / REST API
                     ▼
            Django REST Backend
                     │
        ┌────────────┼─────────────┐
        │            │             │
        ▼            ▼             ▼
   File Upload   Preprocessing   AI Agent
        │            │             │
        └────────────┼─────────────┘
                     ▼
              Pandas DataFrame
                     │
                     ▼
          Data Transformation
                     │
                     ▼
            Processed Dataset
                     │
                     ▼
               File Storage
                     │
                     ▼
              API Response
                     │
                     ▼
             React Frontend
```

---

# 🛠️ Technology Stack

## Backend Framework

- **Python**
- **Django**
- **Django REST Framework**

## Data Processing

- **Pandas**
- **NumPy**
- **SciPy**

## Machine Learning / Data Transformation

- **Scikit-learn**

The backend uses Scikit-learn utilities for:

- Standard scaling
- Min-max scaling
- Robust scaling
- Label encoding
- PCA
- Variance-based feature selection
- Polynomial feature generation

## Supported File Formats

The system currently supports:

- `.csv`
- `.xlsx`

---

# ✨ Backend Features

## 1. Dataset Upload

Users can upload CSV or Excel files through the frontend.

The backend:

1. Receives the uploaded file.
2. Stores the file.
3. Loads it into a Pandas DataFrame.
4. Extracts column information.
5. Generates a preview.
6. Returns the file ID to the frontend.

The response contains:

```json
{
    "id": "file-id",
    "columns": [
        "column1",
        "column2",
        "column3"
    ],
    "preview": [
        {
            "column1": "value",
            "column2": 10,
            "column3": "value"
        }
    ]
}
```

The preview is generated using the first five rows of the dataset.

---

# 2. Basic Data Preprocessing

The backend provides a preprocessing API capable of applying multiple transformations to an uploaded dataset.

The preprocessing pipeline supports:

```text
Drop Columns
     ↓
Drop Rows
     ↓
Remove Duplicates
     ↓
Handle Missing Values
     ↓
Handle Outliers
     ↓
Convert Data Types
     ↓
Encode Categorical Data
     ↓
Scale Numerical Data
     ↓
Feature Selection
     ↓
Save Processed Dataset
```

---

# 3. Column and Row Removal

Specific columns can be removed using the preprocessing configuration.

Example:

```json
{
    "drop_columns": [
        "PassengerId",
        "Name"
    ]
}
```

Rows can also be removed by specifying their indexes.

```json
{
    "drop_rows": [
        0,
        5,
        10
    ]
}
```

The backend safely ignores invalid column names or row indexes.

---

# 4. Duplicate Removal

Duplicate rows can be removed by enabling:

```json
{
    "remove_duplicates": true
}
```

Internally, the backend uses Pandas duplicate detection and removes repeated records.

---

# 5. Missing Value Handling

The backend supports multiple missing-value strategies.

### Drop Missing Rows

```json
{
    "handle_missing": "drop"
}
```

### Mean Imputation

```json
{
    "handle_missing": "mean"
}
```

Mean replacement is applied to numerical columns.

### Median Imputation

```json
{
    "handle_missing": "median"
}
```

### Mode Imputation

```json
{
    "handle_missing": "mode"
}
```

Mode-based replacement can be useful for categorical variables and other columns where the most frequent value is appropriate.

---

# 6. Outlier Handling

The backend supports two statistical approaches for outlier detection.

## IQR Method

```json
{
    "handle_outliers": "iqr"
}
```

The Interquartile Range method uses:

```text
IQR = Q3 - Q1

Lower Bound = Q1 - 1.5 × IQR

Upper Bound = Q3 + 1.5 × IQR
```

Rows containing numerical values outside these limits are removed.

## Z-Score Method

```json
{
    "handle_outliers": "zscore"
}
```

The backend calculates absolute Z-scores for numerical columns and retains rows where the Z-score is below the configured threshold.

---

# 7. Automatic Data-Type Conversion

The backend can attempt to convert object columns into more useful data types.

When enabled:

```json
{
    "convert_types": true
}
```

The backend attempts:

```text
Object
  │
  ├── Try DateTime
  │
  ├── Try Numeric
  │
  └── Otherwise keep as String
```

This helps datasets containing values that were imported as generic object/string types.

---

# 8. Categorical Encoding

The backend supports categorical feature encoding.

The frontend can specify the columns and encoding method.

Example:

```json
{
    "encoding": {
        "method": "onehot",
        "columns": [
            "Sex",
            "Embarked"
        ]
    }
}
```

## One-Hot Encoding

One-hot encoding creates separate columns for categorical values.

For example:

```text
Sex

male
female
```

can become:

```text
Sex_female
Sex_male
```

## Label Encoding

Label encoding converts categorical values into numerical labels.

Example:

```json
{
    "encoding": {
        "method": "label",
        "columns": [
            "Sex"
        ]
    }
}
```

---

# 9. Feature Scaling

The backend supports three scaling strategies.

## Standard Scaling

```json
{
    "scaling": "standard"
}
```

Uses Scikit-learn's `StandardScaler`.

## Min-Max Scaling

```json
{
    "scaling": "minmax"
}
```

Uses `MinMaxScaler`.

## Robust Scaling

```json
{
    "scaling": "robust"
}
```

Uses `RobustScaler`, which is particularly useful when numerical data contains outliers.

Only numerical columns are passed to the scaling operation.

---

# 10. Feature Selection

The backend provides multiple feature-selection options.

## Variance-Based Selection

```json
{
    "feature_selection": "variance"
}
```

Uses Scikit-learn's `VarianceThreshold` to remove features with zero variance.

## Correlation-Based Selection

```json
{
    "feature_selection": "correlation"
}
```

The backend calculates absolute pairwise correlations and identifies highly correlated features.

The current implementation uses a correlation threshold of `0.95` for automatic removal.

## PCA

```json
{
    "feature_selection": "pca"
}
```

Principal Component Analysis is applied to numerical features.

The current implementation dynamically chooses up to two principal components depending on the dataset dimensions.

---

# 🧩 Advanced Preprocessing

In addition to standard preprocessing, the backend provides a separate advanced preprocessing pipeline.

---

## 11. Polynomial Features

Polynomial and interaction features can be generated using Scikit-learn's `PolynomialFeatures`.

Example:

```json
{
    "polynomial_features": {
        "degree": 2,
        "columns": [
            "Age",
            "Fare"
        ],
        "interaction_only": false
    }
}
```

This can generate features representing relationships such as:

```text
Age
Fare
Age²
Age × Fare
Fare²
```

This is useful for machine learning models that can benefit from nonlinear feature relationships.

---

# 12. Interaction Features

Interaction-only polynomial features can also be generated.

Example:

```json
{
    "polynomial_features": {
        "degree": 2,
        "columns": [
            "Age",
            "Fare"
        ],
        "interaction_only": true
    }
}
```

This focuses on interactions between features without generating the individual squared terms.

---

# 13. Data Binning

Numerical features can be converted into discrete bins.

The backend supports:

- Uniform binning
- Quantile binning
- Manually specified bin edges

### Uniform Binning

```json
{
    "binning": {
        "Age": {
            "strategy": "uniform",
            "bins": 4
        }
    }
}
```

### Quantile Binning

```json
{
    "binning": {
        "Age": {
            "strategy": "quantile",
            "bins": 4
        }
    }
}
```

### Manual Binning

```json
{
    "binning": {
        "Age": [
            0,
            18,
            35,
            60,
            100
        ]
    }
}
```

The backend creates a new column using the `_bin` suffix.

Example:

```text
Age
Age_bin
```

---

# 14. Datetime Feature Extraction

Datetime columns can be transformed into multiple useful features.

Example:

```json
{
    "datetime_features": [
        "Date"
    ]
}
```

The backend extracts:

```text
Date_year
Date_month
Date_day
Date_weekday
```

This makes temporal information easier for machine learning algorithms to consume.

---

# 🤖 Intelligent Preprocessing Agent

One of the main components of the backend is the `PreprocessingAgent`.

The agent receives a data-quality report and makes preprocessing recommendations.

It is implemented as a rule-based decision engine.

The overall concept is:

```text
Dataset
   │
   ▼
Data Quality Report
   │
   ▼
PreprocessingAgent
   │
   ├── Missing Values
   ├── Duplicates
   ├── Outliers
   ├── Correlation
   ├── Feature Engineering
   ├── Datetime Columns
   ├── Polynomial Features
   ├── Categorical Features
   └── Numerical Features
   │
   ▼
Preprocessing Recommendations
```

---

# 🧠 Agent Decision Logic

## Missing Values

If missing values are detected, the agent recommends imputation.

The current strategy is:

```text
Missing values detected
        ↓
Imputation recommended
        ↓
Median or Mode
```

Row deletion is disabled by default in the agent's recommendation.

---

## Duplicate Records

If duplicate records are present:

```text
duplicates > 0
        ↓
drop_duplicates = True
```

Otherwise:

```text
drop_duplicates = False
```

---

## Outliers

The agent evaluates the outlier percentage.

Current rule:

```text
Outlier percentage > 5%
        ↓
Recommend outlier handling
```

Otherwise:

```text
Outlier percentage <= 5%
        ↓
Ignore outliers
```

---

## Correlation

The agent recommends checking feature correlation.

Current configuration:

```text
Threshold: 0.85
Action: Suggest feature reduction
Automatic deletion: Disabled
```

This allows the system to identify potentially redundant features without blindly removing them.

---

## Feature Engineering

For structured tabular data, the agent enables feature engineering recommendations.

---

## Datetime Features

If datetime columns are detected, the agent recommends extracting:

```text
Year
Month
Day
Weekday
```

The agent also recommends dropping the original datetime column after extraction.

---

## Polynomial Features

The agent currently keeps polynomial feature generation disabled by default.

It checks:

```text
Rows > 500
AND
Numerical features >= 2
```

The recommendation is intended primarily for linear models where polynomial expansion may be beneficial.

---

## Encoding

If categorical features exist, the agent recommends one-hot encoding.

```text
Categorical features detected
          ↓
One-hot encoding recommended
```

---

## Scaling

If numerical features exist, the agent selects a scaling strategy based on the outlier percentage.

```text
Numerical features
       │
       ├── Outliers > 5%
       │       └── Robust Scaling
       │
       └── Otherwise
               └── Standard Scaling
```

This allows the recommended scaling technique to adapt to the characteristics of the dataset.

---

# 📊 Data Processing Pipeline

The complete backend preprocessing process can be represented as:

```text
                    Upload Dataset
                          │
                          ▼
                    File Validation
                          │
                          ▼
                  Pandas DataFrame
                          │
                          ▼
                  Dataset Analysis
                          │
                          ▼
              Intelligent Recommendations
                          │
                          ▼
                 User Configuration
                          │
                          ▼
                Basic Preprocessing
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
   Missing Values    Duplicates         Outliers
        │                 │                  │
        └─────────────────┼──────────────────┘
                          ▼
                  Feature Transformation
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
     Encoding          Scaling        Feature Selection
                          │
                          ▼
                 Advanced Processing
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
    Polynomial         Binning          Datetime
     Features                           Extraction
                          │
                          ▼
                 Processed DataFrame
                          │
                          ▼
                  Save Processed File
                          │
                          ▼
                  Return File Metadata
```

---

# 📡 API Architecture

The backend exposes REST APIs through Django REST Framework.

The primary operations are:

```text
POST
│
├── Upload dataset
├── Basic preprocessing
└── Advanced preprocessing

GET
│
└── Download processed dataset
```

The exact URL paths are configured in the Django application's `urls.py`.

---

# 📥 Upload API

### Method

```text
POST
```

### Content Type

```text
multipart/form-data
```

### Input

```text
file=<CSV or Excel file>
```

### Example Response

```json
{
    "id": "db020981-f5b4-4144-85d0-c9aa1c7ae2ca",
    "columns": [
        "PassengerId",
        "Survived",
        "Pclass",
        "Name",
        "Sex",
        "Age"
    ],
    "preview": [
        {
            "PassengerId": 1,
            "Survived": 0,
            "Pclass": 3
        }
    ]
}
```

The file ID is used by subsequent preprocessing operations.

---

# 📤 Basic Preprocessing API

### Method

```text
POST
```

### Request Example

```json
{
    "remove_duplicates": true,
    "handle_missing": "median",
    "handle_outliers": "iqr",
    "convert_types": true,
    "encoding": {
        "method": "onehot",
        "columns": [
            "Sex",
            "Embarked"
        ]
    },
    "scaling": "standard",
    "feature_selection": "correlation"
}
```

### Response

```json
{
    "id": "processed-file-id",
    "columns": [
        "Survived",
        "Age",
        "Fare"
    ],
    "preview": [
        {
            "Survived": 0,
            "Age": 22,
            "Fare": 7.25
        }
    ]
}
```

---

# 🧪 Advanced Preprocessing API

### Request Example

```json
{
    "polynomial_features": {
        "degree": 2,
        "columns": [
            "Age",
            "Fare"
        ],
        "interaction_only": false
    },
    "binning": {
        "Age": {
            "strategy": "quantile",
            "bins": 4
        }
    },
    "datetime_features": [
        "Date"
    ]
}
```

The API returns a new processed-file ID and a preview of the transformed dataset.

---

# 📥 Download API

The backend can retrieve a stored file and return it as a downloadable CSV response.

The generated filename is based on the filename stored for the uploaded/processed file.

---

# ⚙️ Installation

## Prerequisites

Install the following before running the project:

- Python 3.10+
- pip
- Git

Verify Python:

```bash
python --version
```

Verify pip:

```bash
pip --version
```

---

# 1. Clone the Repository

```bash
git clone <YOUR_BACKEND_REPOSITORY_URL>
```

Move into the backend project:

```bash
cd <YOUR_BACKEND_PROJECT_FOLDER>
```

---

# 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
```

Activate:

```bash
source venv/bin/activate
```

After activation, your terminal should show something similar to:

```text
(venv)
```

---

# 3. Install Dependencies

If the repository contains `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Recommended dependencies for this backend include:

```text
Django
djangorestframework
pandas
numpy
scipy
scikit-learn
openpyxl
```

If you need to create the requirements file:

```bash
pip freeze > requirements.txt
```

---

# 4. Configure the Database

Run Django migrations:

```bash
python manage.py makemigrations
python manage.py migrate
```

This creates the required database tables for the application.

---

# 5. Create an Admin User

Optional, but useful if Django Admin is enabled:

```bash
python manage.py createsuperuser
```

Enter:

```text
Username
Email
Password
```

---

# 6. Run the Development Server

```bash
python manage.py runserver
```

The backend will normally start at:

```text
http://127.0.0.1:8000/
```

---

# 🔗 Connecting the React Frontend

After starting Django, the React frontend should communicate with the backend using the Django API base URL.

For local development:

```text
http://127.0.0.1:8000/
```

The frontend repository is:

https://github.com/DohalSri123/DE_Frontend.git

Start the frontend separately according to its README instructions.

The communication flow is:

```text
React
  │
  │ HTTP Request
  ▼
Django REST API
  │
  ▼
Pandas / Scikit-learn
  │
  ▼
Processed Dataset
  │
  ▼
JSON Response
  │
  ▼
React
```

---

# 🌐 CORS Configuration

When running the React frontend and Django backend on different ports, CORS configuration may be required.

For example, during local development the frontend may run on:

```text
http://localhost:5173
```

while Django runs on:

```text
http://127.0.0.1:8000
```

The frontend origin should be configured in Django's CORS settings if `django-cors-headers` is used.

Do not use permissive CORS settings in production unless they are intentionally required.

---

# 📁 Recommended Backend Structure

```text
backend/
│
├── manage.py
│
├── requirements.txt
│
├── README.md
│
├── <django_project>/
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
│
├── <preprocessing_app>/
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── models.py
│   ├── serializers.py
│   ├── urls.py
│   ├── views.py
│   ├── controler.py
│   └── migrations/
│
└── media/
    └── uploaded files
```

---

# 🗂️ File Storage

Uploaded datasets and processed datasets are stored using Django's file storage mechanism.

The workflow is:

```text
Original Dataset
      │
      ▼
UploadedFile
      │
      ▼
Preprocessing
      │
      ▼
New UploadedFile
      │
      ▼
Processed Dataset
```

The backend creates a new stored file when preprocessing is completed instead of overwriting the original dataset.

For example:

```text
original.csv
       ↓
processed_original.csv
```

Advanced preprocessing creates a corresponding advanced output.

---

# 🛡️ Error Handling

The backend handles common API errors such as:

### No file uploaded

```json
{
    "error": "No file uploaded"
}
```

HTTP status:

```text
400 Bad Request
```

### File not found

```json
{
    "error": "File not found"
}
```

HTTP status:

```text
404 Not Found
```

### Unsupported file type

```json
{
    "error": "Unsupported file type"
}
```

HTTP status:

```text
400 Bad Request
```

The backend also catches processing exceptions to prevent invalid input from crashing the API request.

---

# 📊 Example Dataset Workflow

A user can upload a dataset such as:

```text
Titanic-Dataset.csv
```

The backend can then perform:

```text
1. Upload Titanic Dataset
          ↓
2. Inspect columns and preview
          ↓
3. Identify missing values
          ↓
4. Detect duplicate records
          ↓
5. Analyze numerical features
          ↓
6. Detect outliers
          ↓
7. Encode categorical features
          ↓
8. Scale numerical features
          ↓
9. Perform feature selection
          ↓
10. Generate processed dataset
          ↓
11. Store processed dataset
          ↓
12. Return processed file ID
```

The frontend can then display the resulting dataset and allow the user to download it.

---

# 🔬 Design Philosophy

The backend follows a modular preprocessing approach rather than forcing every dataset through the same transformation pipeline.

Different datasets have different characteristics.

For example:

```text
Dataset A
→ Missing values
→ Categorical columns
→ Few outliers

Dataset B
→ No missing values
→ Many numerical columns
→ Significant outliers

Dataset C
→ Datetime columns
→ Categorical features
→ Highly correlated numerical features
```

Therefore, preprocessing decisions should depend on the dataset itself.

The Intelligent Preprocessing Agent was introduced to automate part of this decision-making process.

---

# 🚧 Current Limitations

The current backend is primarily designed for **structured tabular datasets**.

Current limitations include:

- Large-scale distributed processing is not implemented.
- The intelligent agent currently uses rule-based decision logic.
- Preprocessing operations are primarily designed for tabular CSV/XLSX data.
- Model-specific preprocessing pipelines are not yet fully automated.
- Advanced deep-learning-based preprocessing decisions are not currently implemented.
- Production-scale asynchronous processing is not currently implemented.

---

# 🔮 Future Improvements

Possible future extensions include:

### Large Dataset Processing

- Dask
- Apache Spark
- Distributed processing
- Cloud-based processing

### Advanced AI Preprocessing

- ML-based preprocessing recommendations
- LLM-assisted preprocessing explanations
- Dataset-specific preprocessing strategies
- Automatic preprocessing pipeline generation

### AutoML

- Automatic model selection
- Hyperparameter optimization
- Cross-validation
- Automated feature engineering

### Additional Data Types

- Text
- Images
- Logs
- Time-series data
- JSON datasets

### Production Improvements

- Background processing using Celery
- Redis task queue
- Cloud object storage
- PostgreSQL
- Authentication and authorization
- API rate limiting
- Containerized deployment using Docker

---

# 🔐 Security Considerations

Before deploying this backend publicly:

- Set `DEBUG=False`
- Store `SECRET_KEY` in environment variables
- Configure `ALLOWED_HOSTS`
- Configure production CORS origins
- Use HTTPS
- Validate uploaded files
- Restrict maximum upload size
- Avoid exposing internal error details
- Secure media/file storage
- Use environment variables for database credentials
- Never commit secrets to GitHub

Example `.env` values:

```text
SECRET_KEY=your-secret-key
DEBUG=False
DATABASE_URL=your-database-url
```

Add `.env` to `.gitignore`.

---

# 🚀 Production Deployment Checklist

Before deploying the Django backend:

```text
☐ requirements.txt created
☐ DEBUG=False
☐ SECRET_KEY stored securely
☐ ALLOWED_HOSTS configured
☐ CORS configured
☐ Production database configured
☐ Static files configured
☐ Media storage configured
☐ HTTPS enabled
☐ Environment variables configured
☐ Upload size limits configured
☐ Error handling verified
☐ API endpoints tested
```

---

# 🧪 Testing the Backend

The APIs can be tested using:

- Postman
- Thunder Client
- Frontend application
- Browser for GET/download endpoints

A typical test sequence is:

```text
1. Start Django
       ↓
2. Upload dataset
       ↓
3. Store returned file ID
       ↓
4. Send preprocessing request
       ↓
5. Receive processed file ID
       ↓
6. Request processed dataset
       ↓
7. Download result
```

---

# 📚 Main Python Components

## `views.py`

The main Django API views are responsible for:

- Receiving HTTP requests
- Reading uploaded datasets
- Creating Pandas DataFrames
- Applying preprocessing operations
- Creating processed files
- Returning JSON responses
- Downloading processed datasets

The main operations include:

```text
UploadFileView
PreprocessFileView
AdvancedPreprocessFileView
download_csv
```

---

## `controler.py`

Contains the `PreprocessingAgent`.

The agent receives a dataset quality report and generates preprocessing decisions.

Main decision functions include:

```text
decide_missing_values()
decide_duplicates()
decide_outliers()
decide_correlation()
decide_feature_engineering()
decide_datetime_features()
decide_polynomial_features()
decide_encoding()
decide_scaling()
```

The `run()` method executes these decisions and returns the complete recommendation dictionary.

---

# 📌 Summary

This backend provides the core data-processing engine for the Intelligent Automated Data Preprocessing System.

It combines:

```text
Django REST Framework
        +
Pandas
        +
NumPy
        +
SciPy
        +
Scikit-learn
        +
Intelligent Rule-Based Decisions
```

to create an automated workflow for preparing structured datasets for machine learning.

The system allows users to move from:

```text
Raw Dataset
     ↓
Data Quality Analysis
     ↓
Intelligent Recommendations
     ↓
Preprocessing
     ↓
Feature Engineering
     ↓
Processed Dataset
     ↓
Machine Learning Ready Data
```

---

# 🔗 Project Links

### Frontend

https://github.com/DohalSri123/DE_Frontend.git

### Project Demo

https://youtu.be/VishvIFsGqY

---

# 👨‍💻 Project Information

**Project:** Intelligent Automated Data Preprocessing System

**Backend:** Django + Django REST Framework

**Frontend:** React + Vite + Tailwind CSS

**Data Processing:** Pandas + NumPy + SciPy

**Machine Learning:** Scikit-learn

**Supported Data:** CSV and Excel

---

## 📄 License

This project is developed for educational, academic, and portfolio purposes.
