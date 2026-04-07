# UI/UX Documentation — Streamlit Dashboard (SEO Voice Search ML Project)

This document describes the complete UI structure, UI components, and UX intent of the Streamlit dashboard implemented in `streamlit_app.py`.

---

## 1) Product Overview (What the UI is)

**Application type:** Single-page Streamlit app with **sidebar-driven navigation** (5 logical “pages”) and a **wide dashboard layout**.

**Primary goal:** Present the end-to-end ML workflow (dataset → model comparison → feature importance → deep diagnostics → SEO actions) in a way that is:

- **Demo-friendly:** Clear headings, guided explanation panels, big visuals, minimal clicks.
- **Interpretation-heavy:** “Insight” callouts translate charts into meaning.
- **Action-oriented:** Final page converts findings into SEO recommendations.

**Target audience:** Academic evaluators + non-technical stakeholders + SEO practitioners.

---

## 2) Information Architecture (IA)

### 2.1 Pages / Sections
The dashboard is organized into 5 navigation destinations (shown as sidebar buttons):

1. **📈 Dataset Overview** — data size, balance, and quality
2. **🤖 Model Performance** — compare algorithms by accuracy & speed
3. **🎯 Feature Importance** — interpretability + interactive filtering
4. **📊 Detailed Analysis** — model diagnostics per class
5. **💡 SEO Insights** — practical recommendations and drilldowns

### 2.2 Navigation Pattern
**Navigation model:** Sidebar buttons update `st.session_state.current_page`.

**Why this pattern is used:**
- Feels like a “dashboard menu” (familiar to users)
- Large click targets (full-width buttons)
- Simple mental model: one selection = one page

---

## 3) Global Layout & Visual Design System

### 3.1 Page-Level Layout
**Wide layout (`layout="wide"`):**
- Maximizes horizontal space for charts and tables
- Reduces vertical scrolling
- Encourages side-by-side comparisons via column layouts

**Sidebar expanded by default:**
- Ensures navigation is immediately discoverable
- Supports quick switching between sections during a demo

### 3.2 Dark Theme (Global Styling)
The UI uses custom CSS injected through `st.markdown(..., unsafe_allow_html=True)`.

**Primary UX reasons:**
- High-contrast readability (white text on dark background)
- “Professional dashboard” look
- Visual emphasis on Plotly charts and highlighted panels

**Key global theme behaviors:**
- Main app background forced to a dark tone
- Most text globally forced to white for consistent contrast
- Card-like surfaces used to visually group content

### 3.3 Typography and Hierarchy
**Main header (`.main-header`):**
- Large title with blue accent and shadow
- Communicates app identity immediately

**Section header (`.sub-header`):**
- Left border accent + background tint
- Ensures each page starts with a strong anchor

### 3.4 Reusable UI “Card” Components
These are not Streamlit-native components; they are HTML blocks styled via CSS.

1. **Student / project intro card (`.student-info`)**
   - Gradient card with project metadata
   - Purpose: credibility + context + academic framing

2. **Metric tiles (`.metric-card`)**
   - Used on Dataset page to display KPI-like values
   - Purpose: fast scanning; “at-a-glance” dataset validation

3. **Explanation panels (`.page-explanation`)**
   - Used at the top of each page
   - Purpose: reduce confusion; explain “what/why/what you’ll see”

4. **Insight panels (`.insight-box`)**
   - Used throughout to interpret results
   - Purpose: convert numbers/charts into meaning and conclusions

5. **Recommendation cards**
   - `.seo-action-card` (priority SEO actions)
   - `.technical-rec-card` (technical recommendations)
   - Purpose: make action items visually prominent and skimmable

### 3.5 Sidebar Button Styling
Sidebar buttons are restyled to behave like navigation menu items:
- Full width
- Dark background, blue border
- Hover state flips to blue background and dark text

UX goal: make navigation obvious, consistent, and comfortable to click.

---

## 4) Cross-Cutting UX Behaviors

### 4.1 Loading & Perceived Performance
**Spinner:** When preprocessing/training is happening, a spinner (“🔄 Preprocessing data...”) is shown.

UX goal:
- Explain why content is delayed
- Prevent “blank screen” anxiety
- Improve perceived performance during model training

### 4.2 Caching (Responsiveness)
Core data and computation are cached using `@st.cache_data`.

UX goal:
- Prevent redoing expensive work on every interaction
- Make slider/selectbox changes feel smoother

### 4.3 Defensive Feedback (Error/Success States)
- If the dataset file is missing, the UI shows a clear error and stops.
- If missing values are absent, the UI shows a success message.

UX goal:
- Clear recovery guidance
- Avoid half-rendered confusing screens

### 4.4 Plotly Interaction Defaults
Most charts are Plotly-based:
- Hover tooltips on data points
- Zoom / pan controls
- Ability to download chart images (camera icon in Plotly toolbar)

UX goal:
- Enable deeper exploration without extra UI widgets

### 4.5 How the “Backend” Plugs Into the “Frontend” (Data + ML Flow)
This project does **not** have a separate web backend (like Flask/FastAPI) talking to a frontend over REST APIs.

Instead, the **Streamlit app is both the UI layer and the execution layer**:
- The UI is declared with Streamlit functions (buttons, selectbox, slider, charts, tables).
- The “backend” is the Python code that loads data, preprocesses it, trains models, and computes metrics.
- Both run in the **same Python process** when you execute `streamlit run streamlit_app.py`.

#### 4.5.1 High-level request lifecycle (what happens on every UI interaction)
Streamlit works on a **rerun model**:
- When a user clicks a button, changes a selectbox, moves a slider, etc., Streamlit **reruns the script** from top to bottom.
- The app uses caching + session state so these reruns do not feel like a full restart.

UX impact:
- UI feels interactive (inputs update outputs immediately).
- Without caching, heavy computations (like model training) would make the UI feel slow.

#### 4.5.2 “Backend” modules inside `streamlit_app.py`
The core backend-like functions are:

- `load_data()`
   - Reads `Labeled Dataset.csv` from the project folder.
   - If the file is missing, the UI shows a clear error and the app stops rendering further pages.

- `preprocess_data(df)`
   - Handles missing values:
      - Numeric columns: fill with median
      - Categorical/object columns: fill with mode (or `Unknown`)
   - Encodes categorical columns using `LabelEncoder`.
   - Produces a processed dataframe used for model training.

- `train_models(df_processed)`
   - Splits into X (features) and y (target column `class`).
   - Scales features using `StandardScaler`.
   - Splits into train/test (stratified) and trains:
      - Random Forest
      - SVM
      - Logistic Regression
   - Returns:
      - A `results` dictionary containing accuracy, training time, predictions
      - Trained model objects
      - Train/test arrays and feature column names

These functions are the computation engine feeding every page.

#### 4.5.3 Caching: how UI remains responsive
The app uses `@st.cache_data` on `load_data()`, `preprocess_data()`, and `train_models()`.

What that means for UI/UX:
- On the first run, preprocessing/training can take noticeable time (hence the spinner).
- On subsequent reruns (triggered by navigation, selectbox, slider), Streamlit will reuse cached outputs as long as the function inputs and code are unchanged.
- This makes the navigation buttons and interactive slider feel much faster than they would otherwise.

#### 4.5.4 Session state: how navigation works
The sidebar buttons set `st.session_state.current_page`.

What that means:
- Clicking a navigation button triggers a rerun.
- On rerun, the script reads the session state and decides which page function to render.
- This makes the navigation behave like persistent routing even though it’s a single Streamlit script.

#### 4.5.5 Data flow into each UI page (what consumes what)
After loading + preprocessing + training, the app calls one of these page render functions depending on the current page:

- Dataset Overview
   - Consumes raw `df` for:
      - Metrics (samples/features/classes/completeness)
      - Class distribution charts
      - Preview table and missing-value checks

- Model Performance
   - Consumes `results` for:
      - Rankings dataframe
      - Accuracy/time charts
      - Radar chart

- Feature Importance
   - Consumes `trained_models['Random Forest']` and `feature_columns` for:
      - Feature importance dataframe
      - Top-15 chart + top-10 list
      - Slider-based filtering of features

- Detailed Analysis
   - Consumes `results[model_choice]` (predictions/accuracy) and `y_test` for:
      - Classification report table
      - Confusion matrix
      - Per-class accuracy chart

- SEO Insights
   - Consumes `results` for best model summary
   - Consumes Random Forest feature importances + helper functions for:
      - Top-5 expander drilldowns
      - Feature-specific recommendation lists

#### 4.5.6 Important “data contracts” the UI assumes
For the UI to work reliably, the dataset must conform to these expectations:
- A target column named `class` exists.
- Feature columns are a mix of numeric and/or categorical values.
- The file is available at the relative path `Labeled Dataset.csv` in the same folder as the app.

If these assumptions change (file name, target column name, schema), the UI will either error or show misleading outputs.

---

## 5) Page-by-Page UI Breakdown

## Page 1 — 📈 Dataset Overview
**Purpose:** Confirm dataset structure, quality, and class balance before trusting ML outputs.

### 5.1 Top-of-page components
1. **Sub-header:** “📈 Dataset Overview”
2. **Explanation panel (`.page-explanation`)**
   - Explains purpose, importance, and what will be displayed

### 5.2 KPI / Metrics Row (4 columns)
The page starts with 4 large metric tiles:

1. **📊 Total Samples**
   - Shows number of rows in the dataset
   - UX: instant dataset scale validation

2. **🔢 Features**
   - Shows number of feature columns (excluding target)
   - UX: clarifies dimensionality for ML

3. **🎯 Classes**
   - Shows number of unique ranking classes
   - UX: sets expectation about classification complexity

4. **✅ Completeness**
   - Computes overall non-null percentage
   - UX: “data quality confidence” indicator

### 5.3 Ranking Class Explanation (`.insight-box`)
A detailed panel explaining:
- What A–T classes represent
- How to interpret class groups (A best, T worst)
- Why this label design matters for ML learning

UX goal: remove ambiguity so the charts below are meaningful.

### 5.4 Visualizations (2-column layout)
1. **Left: Class Distribution Bar Chart**
   - X: class labels (A…T)
   - Y: count per class
   - Color encodes magnitude
   - UX: makes imbalance easy to spot

2. **Right: Class Distribution Pie Chart**
   - Slice = proportion per class
   - Labels displayed inside slices
   - UX: quick “percentage feel” of the dataset

### 5.5 Balance Interpretation (`.insight-box`)
A callout explaining why balanced classes matter:
- Avoids bias
- Improves model generalization across all classes

### 5.6 Dataset Preview Table
`st.dataframe(df.head(10))`

UX goal:
- Trust-building (show real rows)
- Helps users understand feature types and values

### 5.7 Data Quality Section
- Computes missing values per column
- If missing exists: shows a table (count + percentage)
- If no missing: shows a green success message

UX goal:
- Make data quality transparent
- Provide immediate “OK” confirmation when clean

---

## Page 2 — 🤖 Model Performance Comparison
**Purpose:** Identify the best traditional ML algorithm for this dataset.

### 5.8 Top-of-page components
1. **Sub-header:** “🤖 Model Performance Comparison”
2. **Explanation panel (`.page-explanation`)**

### 5.9 Model Rankings Table
A dataframe with:
- Model name
- Accuracy (formatted %)
- Training time (seconds)
- Qualitative performance label (Excellent/Good/Fair)

UX goal:
- Summarize results in a scannable way
- Allow quick “which model wins?” analysis

### 5.10 Best Model Highlight (`.insight-box`)
A focused callout that announces the best model by accuracy.

UX goal:
- Reduce interpretation work
- Make the conclusion obvious during a demo

### 5.11 Visual Comparisons (2-column charts)
1. **Accuracy bar chart**
   - Fixed 0–1 y-axis range (prevents exaggerated visuals)
   - Color encodes accuracy

2. **Training time bar chart**
   - Shows computational cost per model

UX goal:
- Make tradeoffs visible
- Support “accuracy vs speed” discussion

### 5.12 Radar Chart (Comprehensive Comparison)
A polar chart combining:
- Normalized accuracy
- Inverse normalized training time (faster = better)

UX goal:
- Provide a single compact “shape-based” comparison
- Useful for presenting tradeoffs quickly

---

## Page 3 — 🎯 Feature Importance Analysis
**Purpose:** Explain which SEO factors influence voice-search ranking prediction.

### 5.13 Top-of-page components
1. **Sub-header:** “🎯 Feature Importance Analysis”
2. **Explanation panel (`.page-explanation`)**

### 5.14 Summary Metrics Row (3 columns, Streamlit `st.metric`)
1. **🔝 Most Important Feature**
   - Shows feature name + top importance score

2. **🎯 Top 5 Features Impact**
   - Sum of importances of top 5 features
   - Presented as a percentage of total importance

3. **⚡ High Impact Features**
   - Count of features above an importance threshold (>5%)

UX goal:
- Provide immediate interpretability summary before charts

### 5.15 Main Content Layout (2:1 columns)
**Left (dominant):** Top 15 feature importance horizontal bar chart
- Helps identify major drivers quickly

**Right (supporting):** “Top 10 Features” list
- Shows:
  - Feature code
  - Expanded full name/meaning
  - Numeric importance
  - Progress bar relative to top feature

UX goal:
- Combine “visual ranking” with “readable explanation”

### 5.16 Importance Distribution Histogram
Shows how importance values are distributed.

UX goal:
- Determine whether influence is concentrated or spread across features

### 5.17 Interactive Feature Explorer
**Instruction panel (`.insight-box`)** explains the slider concept.

**Slider:** Minimum importance threshold
- Adjusting it filters the feature list

**Dynamic summary text:**
- Number of features selected
- Simple “strategy” interpretation

**Filtered feature table:**
- Displays only features above the threshold

UX goal:
- Make the page interactive
- Let users decide “how many factors to focus on”

---

## Page 4 — 📊 Detailed Model Analysis
**Purpose:** Deep diagnostics for a single selected model.

### 5.18 Top-of-page components
1. **Sub-header:** “📊 Detailed Model Analysis”
2. **Explanation panel (`.page-explanation`)**

### 5.19 Primary control: Model Selectbox
**Selectbox:** “Select Model for Detailed Analysis”
- Drives all downstream content (report, confusion matrix, class bars)

UX goal:
- Keep a single diagnostic page while allowing switching

### 5.20 Two-column diagnostics
1. **Left: Accuracy Gauge**
   - Visual “speedometer” style accuracy indicator
   - Uses color bands to communicate quality levels

2. **Right: Classification Report Table**
   - Precision/Recall/F1/Support shown as a dataframe

UX goal:
- Provide a “headline metric” + “detailed metrics” side by side

### 5.21 Confusion Matrix Heatmap
- Visualizes correct vs incorrect predictions per class

UX goal:
- Reveal systematic confusion patterns

### 5.22 Per-Class Accuracy Bar Chart
- Accuracy per class with color scale

UX goal:
- Identify which ranking classes are hardest to predict

### 5.23 Insights Panel (`.insight-box`)
Summarizes:
- Best performing class
- Most challenging class
- Average and variability across classes

UX goal:
- Convert diagnostics into quick conclusions

---

## Page 5 — 💡 SEO Insights & Recommendations
**Purpose:** Convert ML findings into actionable SEO strategy.

### 5.24 Top-of-page components
1. **Sub-header:** “💡 SEO Insights & Recommendations”
2. **Explanation panel (`.page-explanation`)**

### 5.25 Key Findings Summary (`.insight-box`)
Highlights:
- Best model and accuracy
- Dataset scale
- Traditional ML success framing

UX goal:
- Executive summary for non-technical users

### 5.26 Recommendations (2-column card layout)
1. **Left: Priority SEO Actions** (`.seo-action-card`)
   - Strategy and content-focused actions

2. **Right: Technical Recommendations** (`.technical-rec-card`)
   - Technical SEO and implementation actions

UX goal:
- Make recommendations visually prominent
- Easy to read aloud during a demo

### 5.27 Data-Driven Feature Drilldowns (Expanders)
If Random Forest is available:
- The top 5 most important features become expandable sections
- Each expander includes:
  - Rank number
  - Feature code and full name
  - Importance percentage
  - A list of feature-specific recommendations

UX goal:
- Keep the page tidy while offering depth on demand

### 5.28 Performance Tracking (3 columns)
1. **Key metrics to monitor**
2. **Tools to use**
3. **Monitoring frequency**

UX goal:
- Provide an operational “what next” checklist

---

## 6) Recommended Demo Flow (How to present UI/UX in 2–4 minutes)

1. **Start at Dataset Overview**
   - Mention dataset size, number of features/classes, data completeness
   - Explain A–T classes
   - Show distribution charts

2. **Go to Model Performance**
   - Point out best model and tradeoffs
   - Show accuracy and training time charts

3. **Go to Feature Importance**
   - Highlight top features and what they mean
   - Use slider briefly to show “focus only high impact factors”

4. **Go to Detailed Analysis**
   - Select best model
   - Show confusion matrix and per-class weaknesses

5. **Finish at SEO Insights**
   - Read top recommendations
   - Open one expander to show data-driven actionable advice

---

## 7) Notes / Constraints

- The app is designed as a **guided narrative dashboard** rather than a free-form exploration tool.
- Navigation uses buttons (not tabs) for simplicity and demo pacing.
- The UI intentionally includes explanation and insight panels to support non-technical interpretation.

---

## 8) Source of Truth

- UI implementation: `streamlit_app.py`
- Run command: `streamlit run streamlit_app.py`
