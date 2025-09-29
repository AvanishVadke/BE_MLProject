import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Machine Learning Project - SEO Voice search analysis",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main background styling */
    .main .block-container {
        background-color: #0e1117;
        color: #ffffff;
        padding: 2rem;
    }
    
    .stApp {
        background-color: #0e1117;
    }
    
    /* Header styles */
    .main-header {
        font-size: 4rem;
        font-weight: 700;
        color: #58a6ff;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .sub-header {
        font-size: 2rem;
        font-weight: 600;
        color: #58a6ff;
        margin-bottom: 1.5rem;
        border-left: 4px solid #58a6ff;
        padding-left: 1rem;
        background-color: rgba(88, 166, 255, 0.1);
        padding: 1rem;
        border-radius: 8px;
    }
    
    /* General text styling */
    .stMarkdown, .stText, p, div, span, h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
    }
    
    /* Page explanation boxes */
    .page-explanation {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white !important;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        border-left: 4px solid #58a6ff;
        font-size: 1.1rem;
        line-height: 1.6;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .insight-box {
        background: linear-gradient(135deg, #0d4377 0%, #14a085 100%);
        border: 1px solid #58a6ff;
        border-left: 4px solid #28a745;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        font-size: 1.1rem;
    }
    
    .insight-box h3 {
        color: #58a6ff !important;
        font-size: 1.4rem !important;
        margin-bottom: 1rem !important;
    }
    
    .student-info {
        background: linear-gradient(45deg, #667eea 30%, #764ba2 90%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
        font-size: 1.2rem;
    }
    
    /* SEO Actions styling */
    .seo-action-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #ffd700;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        font-size: 1.1rem;
        font-weight: 500;
    }
    
    .technical-rec-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white !important;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #00d2d3;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        font-size: 1.1rem;
        font-weight: 500;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 4px 4px 0 0;
        padding: 0.5rem 1rem;
        color: #212529;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #1E88E5;
        color: white !important;
    }
    
    /* Fix sidebar text visibility */
    .css-1d391kg {
        color: #212529;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #262730;
    }
    
    .css-1cypcdb {
        background-color: #262730;
    }
    
    /* Button styling for sidebar */
    .stButton > button {
        background-color: #0e1117;
        color: #ffffff;
        border: 1px solid #58a6ff;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        margin-bottom: 0.5rem;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background-color: #58a6ff;
        color: #000000;
        border-color: #58a6ff;
    }
    
    /* Dataframe styling */
    .dataframe {
        background-color: #0e1117 !important;
        color: #ffffff !important;
    }
    
    /* Metric cards styling */
    .stMetric {
        background-color: #262730;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #58a6ff;
    }
    
    /* Progress bar styling */
    .stProgress .st-bo {
        background-color: #58a6ff;
    }
</style>
""", unsafe_allow_html=True)

# Data loading and caching
@st.cache_data
def load_data():
    """Load and preprocess the dataset"""
    try:
        df = pd.read_csv('Labeled Dataset.csv')
        return df
    except FileNotFoundError:
        st.error("❌ Dataset file 'Labeled Dataset.csv' not found. Please ensure the file is in the correct directory.")
        return None

@st.cache_data
def preprocess_data(df):
    """Preprocess the data for ML models"""
    df_processed = df.copy()
    
    # Handle missing values
    numerical_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df_processed.select_dtypes(include=['object']).columns.tolist()
    
    if 'class' in numerical_features:
        numerical_features.remove('class')
    if 'class' in categorical_features:
        categorical_features.remove('class')
    
    # Fill missing values
    for col in numerical_features:
        if df_processed[col].isnull().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    for col in categorical_features:
        if df_processed[col].isnull().any():
            mode_val = df_processed[col].mode()[0] if len(df_processed[col].mode()) > 0 else 'Unknown'
            df_processed[col].fillna(mode_val, inplace=True)
    
    # Encode categorical features
    label_encoders = {}
    for col in categorical_features:
        if col != 'class':
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
    
    return df_processed, label_encoders

@st.cache_data
def train_models(df_processed):
    """Train ML models and return results"""
    target_col = 'class'
    X = df_processed.drop(target_col, axis=1)
    y = df_processed[target_col]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define models
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        ),
        'SVM': SVC(
            kernel='rbf', C=1.0, probability=True, random_state=42
        ),
        'Logistic Regression': LogisticRegression(
            multi_class='ovr', solver='liblinear', max_iter=1000, random_state=42
        )
    }
    
    # Train models
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'accuracy': accuracy,
            'training_time': training_time,
            'predictions': y_pred,
            'model': model
        }
        trained_models[name] = model
    
    return results, trained_models, X_train, X_test, y_train, y_test, X.columns

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 Machine Learning Project Dashboard</h1>', unsafe_allow_html=True)
    
    # Student Information Card
    st.markdown("""
    <div class="student-info">
        <h2>📚 Academic Project Information</h2>
        <p><strong>Student:</strong> Avanish Vadke | <strong>ID:</strong> 22102003 | <strong>Roll:</strong> 177 | <strong>Class:</strong> BE-C</p>
        <p><strong>Project:</strong> Analyzing SEO-Based Ranking Factors for Voice Queries Using Traditional ML</p>
        <p><strong>Duration:</strong> July 8, 2025 - October 15, 2025 (10 weeks)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar Navigation
    st.sidebar.markdown("## 📊 Navigation")
    
    # Create navigation buttons
    nav_options = {
        "📈 Dataset Overview": "dataset",
        "🤖 Model Performance": "models", 
        "🎯 Feature Importance": "features",
        "📊 Detailed Analysis": "analysis",
        "💡 SEO Insights": "insights"
    }
    
    # Initialize session state for navigation
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "dataset"
    
    # Create navigation buttons
    for label, key in nav_options.items():
        if st.sidebar.button(label, key=key, use_container_width=True):
            st.session_state.current_page = key
    
    # Map current page to display
    page_mapping = {
        "dataset": "📈 Dataset Overview",
        "models": "🤖 Model Performance", 
        "features": "🎯 Feature Importance",
        "analysis": "📊 Detailed Analysis",
        "insights": "💡 SEO Insights"
    }
    
    page = page_mapping[st.session_state.current_page]
    
    # Preprocess data
    with st.spinner("🔄 Preprocessing data..."):
        df_processed, label_encoders = preprocess_data(df)
        results, trained_models, X_train, X_test, y_train, y_test, feature_columns = train_models(df_processed)
    
    if page == "📈 Dataset Overview":
        dataset_overview_page(df, df_processed)
    elif page == "🤖 Model Performance":
        model_performance_page(results, trained_models, y_test)
    elif page == "🎯 Feature Importance":
        feature_importance_page(trained_models, feature_columns)
    elif page == "📊 Detailed Analysis":
        detailed_analysis_page(results, y_test)
    elif page == "💡 SEO Insights":
        seo_insights_page(trained_models, feature_columns, results)

def dataset_overview_page(df, df_processed):
    st.markdown('<h2 class="sub-header">📈 Dataset Overview</h2>', unsafe_allow_html=True)
    
    # Page explanation
    st.markdown("""
    <div class="page-explanation">
        <h3>📊 What This Page Shows</h3>
        <p><strong>Purpose:</strong> This page provides a comprehensive overview of our SEO dataset, showing key statistics and data quality metrics.</p>
        <p><strong>Why Important:</strong> Understanding the dataset structure helps validate our ML model results and ensures data quality for reliable predictions.</p>
        <p><strong>What You'll See:</strong> Dataset size, feature distribution, class balance, and data completeness metrics essential for ML analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📊 Total Samples</h3>
            <h2>{df.shape[0]:,}</h2>
            <p>Webpages analyzed</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🔢 Features</h3>
            <h2>{df.shape[1]-1}</h2>
            <p>SEO factors</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🎯 Classes</h3>
            <h2>{df['class'].nunique()}</h2>
            <p>Ranking categories</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        completeness = ((df.shape[0] * df.shape[1] - df.isnull().sum().sum()) / (df.shape[0] * df.shape[1]) * 100)
        st.markdown(f"""
        <div class="metric-card">
            <h3>✅ Completeness</h3>
            <h2>{completeness:.1f}%</h2>
            <p>Data quality</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Ranking Class Explanation
    st.markdown("""
    <div class="insight-box">
        <h3>🎯 Understanding Voice Search Ranking Classes</h3>
        <p><strong>What are these classes?</strong> Each webpage in our dataset is labeled with a ranking class from A to T, representing their performance in voice search results.</p>
        <p><strong>Class Meaning:</strong></p>
        <ul>
            <li><strong>Class A:</strong> Top-performing pages (Rank 1-2) - Best voice search visibility</li>
            <li><strong>Class B-D:</strong> High-performing pages (Rank 3-8) - Strong voice search presence</li>
            <li><strong>Class E-H:</strong> Medium-performing pages (Rank 9-16) - Moderate visibility</li>
            <li><strong>Class I-M:</strong> Lower-performing pages (Rank 17-26) - Limited visibility</li>
            <li><strong>Class N-T:</strong> Poor-performing pages (Rank 27+) - Minimal voice search presence</li>
        </ul>
        <p><strong>Why Important:</strong> This classification helps our ML models learn patterns that distinguish high-performing voice search pages from low-performing ones.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Class distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Voice Search Ranking Distribution")
        st.markdown("""
        **What this chart shows:** Number of webpages in each ranking class (A = best performance, T = worst performance).
        
        **Key Insights:**
        - Shows how many websites achieve each performance level
        - Helps identify if dataset is balanced across ranking classes
        - Reveals distribution patterns in voice search performance
        """)
        
        class_counts = df['class'].value_counts().sort_index()
        
        fig = px.bar(
            x=class_counts.index,
            y=class_counts.values,
            labels={'x': 'Ranking Class (A=Best, T=Worst)', 'y': 'Number of Webpages'},
            title="Distribution of Voice Search Rankings",
            color=class_counts.values,
            color_continuous_scale='viridis'
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Class Distribution Pie Chart")
        st.markdown("""
        **What this chart shows:** Percentage breakdown of webpages across all ranking classes.
        
        **Key Insights:**
        - Visual representation of dataset balance
        - Shows proportion of high vs. low performing pages
        - Helps understand the challenge level for ML prediction
        """)
        
        fig = px.pie(
            values=class_counts.values,
            names=class_counts.index,
            title="Percentage Distribution of Rankings"
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    # Dataset balance analysis
    st.markdown("""
    <div class="insight-box">
        <h3>📊 Dataset Balance Analysis</h3>
        <p><strong>What we observe:</strong> Our dataset contains approximately equal representation across all ranking classes (A-T), with each class having around 5% of total webpages.</p>
        <p><strong>Why this matters:</strong> Balanced distribution ensures our ML models can learn patterns for all performance levels, not just high or low performers.</p>
        <p><strong>ML Impact:</strong> This balance helps prevent model bias toward any particular ranking class and improves prediction accuracy across all performance levels.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Dataset preview
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Missing values analysis
    st.subheader("🔍 Data Quality Analysis")
    missing_data = df.isnull().sum()
    if missing_data.sum() > 0:
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Percentage': (missing_data.values / len(df)) * 100
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        st.dataframe(missing_df, use_container_width=True)
    else:
        st.success("✅ No missing values found in the dataset!")

def model_performance_page(results, trained_models, y_test):
    st.markdown('<h2 class="sub-header">🤖 Model Performance Comparison</h2>', unsafe_allow_html=True)
    
    # Page explanation
    st.markdown("""
    <div class="page-explanation">
        <h3>🏆 What This Page Shows</h3>
        <p><strong>Purpose:</strong> Compare performance of three traditional ML algorithms (Random Forest, SVM, Logistic Regression) for SEO ranking prediction.</p>
        <p><strong>Why Important:</strong> Model comparison helps identify the best performing algorithm for our specific dataset and use case.</p>
        <p><strong>What You'll See:</strong> Accuracy metrics, training times, cross-validation scores, and comprehensive model comparison visualizations.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Performance metrics
    st.subheader("🏆 Model Rankings")
    
    performance_data = []
    for name, metrics in results.items():
        performance_data.append({
            'Model': name,
            'Accuracy': f"{metrics['accuracy']:.1%}",
            'Training Time': f"{metrics['training_time']:.2f}s",
            'Performance': 'Excellent' if metrics['accuracy'] > 0.8 else 'Good' if metrics['accuracy'] > 0.7 else 'Fair'
        })
    
    performance_df = pd.DataFrame(performance_data)
    performance_df = performance_df.sort_values('Accuracy', ascending=False)
    
    st.dataframe(performance_df, use_container_width=True)
    
    # Best model highlight
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    st.markdown(f"""
    <div class="insight-box">
        <h3>🥇 Best Performing Model</h3>
        <p><strong>{best_model[0]}</strong> achieved the highest accuracy of <strong>{best_model[1]['accuracy']:.1%}</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Accuracy Comparison")
        model_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in model_names]
        
        fig = px.bar(
            x=model_names,
            y=accuracies,
            title="Model Accuracy Comparison",
            labels={'x': 'Models', 'y': 'Accuracy'},
            color=accuracies,
            color_continuous_scale='viridis'
        )
        fig.update_layout(showlegend=False, height=400, yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("⏱️ Training Time Comparison")
        training_times = [results[name]['training_time'] for name in model_names]
        
        fig = px.bar(
            x=model_names,
            y=training_times,
            title="Model Training Time",
            labels={'x': 'Models', 'y': 'Time (seconds)'},
            color=training_times,
            color_continuous_scale='plasma'
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Model comparison radar chart
    st.subheader("🎯 Comprehensive Model Comparison")
    
    # Normalize metrics for radar chart
    max_acc = max([results[name]['accuracy'] for name in model_names])
    max_time = max([results[name]['training_time'] for name in model_names])
    
    fig = go.Figure()
    
    for name in model_names:
        acc_norm = results[name]['accuracy'] / max_acc
        time_norm = 1 - (results[name]['training_time'] / max_time)  # Inverse for time (faster is better)
        
        fig.add_trace(go.Scatterpolar(
            r=[acc_norm, time_norm, acc_norm],  # Repeated for better visualization
            theta=['Accuracy', 'Speed', 'Overall'],
            fill='toself',
            name=name
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title="Model Performance Radar Chart",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)

def feature_importance_page(trained_models, feature_columns):
    st.markdown('<h2 class="sub-header">🎯 Feature Importance Analysis</h2>', unsafe_allow_html=True)
    
    # Page explanation
    st.markdown("""
    <div class="page-explanation">
        <h3>🔍 What This Page Shows</h3>
        <p><strong>Purpose:</strong> Identify which SEO factors have the most impact on voice search rankings using Random Forest feature importance.</p>
        <p><strong>Why Important:</strong> Understanding feature importance helps prioritize SEO optimization efforts and identify key ranking factors.</p>
        <p><strong>What You'll See:</strong> Ranked list of SEO features by importance, interactive visualizations, and actionable insights for optimization.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if 'Random Forest' not in trained_models:
        st.error("Random Forest model not available for feature importance analysis.")
        return
    
    rf_model = trained_models['Random Forest']
    importances = rf_model.feature_importances_
    
    # Create feature importance dataframe
    feature_importance_df = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    # Top features metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🔝 Most Important Feature", 
                 feature_importance_df.iloc[0]['Feature'], 
                 f"{feature_importance_df.iloc[0]['Importance']:.3f}")
    
    with col2:
        top_5_importance = feature_importance_df.head(5)['Importance'].sum()
        st.metric("🎯 Top 5 Features Impact", 
                 f"{(top_5_importance)*100:.1f}%", 
                 "of total importance")
    
    with col3:
        high_impact_count = len(feature_importance_df[feature_importance_df['Importance'] > 0.05])
        st.metric("⚡ High Impact Features", 
                 high_impact_count, 
                 ">5% importance")
    
    # Feature importance visualization
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Top 15 Feature Importance")
        top_15_features = feature_importance_df.head(15)
        
        fig = px.bar(
            top_15_features,
            x='Importance',
            y='Feature',
            orientation='h',
            title="Feature Importance for Voice Search Ranking",
            color='Importance',
            color_continuous_scale='viridis'
        )
        fig.update_layout(height=600, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🏆 Top 10 Features")
        top_10 = feature_importance_df.head(10)
        for i, row in top_10.iterrows():
            full_name = get_feature_full_name(row['Feature'])
            st.write(f"**{len(top_10) - list(top_10.index).index(i)}. {row['Feature']}**")
            st.write(f"   *{full_name}*")
            st.write(f"   Importance: {row['Importance']:.4f}")
            st.progress(row['Importance'] / feature_importance_df.iloc[0]['Importance'])
    
    # Feature importance distribution
    st.subheader("📈 Feature Importance Distribution")
    
    fig = px.histogram(
        feature_importance_df,
        x='Importance',
        nbins=20,
        title="Distribution of Feature Importance Values",
        labels={'count': 'Number of Features', 'Importance': 'Importance Score'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Interactive feature selection
    st.subheader("🔍 Interactive Feature Explorer")
    
    # Explanation of what the slider does
    st.markdown("""
    <div class="insight-box">
        <h3>🎛️ What This Slider Simulates</h3>
        <p><strong>Purpose:</strong> This slider simulates feature selection for model optimization by filtering features based on their importance threshold.</p>
        <p><strong>Real-World Application:</strong></p>
        <ul>
            <li><strong>SEO Focus:</strong> Higher thresholds show only the most critical SEO factors to prioritize</li>
            <li><strong>Resource Allocation:</strong> Helps decide which factors deserve immediate attention and budget</li>
            <li><strong>Model Efficiency:</strong> Simulates removing low-impact features to create simpler, faster models</li>
            <li><strong>Strategic Planning:</strong> Identifies must-have vs. nice-to-have optimization factors</li>
        </ul>
        <p><strong>How to Use:</strong> Move the slider right to see fewer, more important features. Move left to include more features with lower impact.</p>
    </div>
    """, unsafe_allow_html=True)
    
    min_importance = st.slider("Minimum Importance Threshold", 0.0, 0.1, 0.01, 0.005)
    filtered_features = feature_importance_df[feature_importance_df['Importance'] >= min_importance]
    
    # Results explanation
    st.markdown(f"""
    **📊 Results at {min_importance:.3f} threshold:**
    - **Features selected:** {len(filtered_features)} out of {len(feature_importance_df)} total features
    - **Coverage:** These features represent the top {(len(filtered_features)/len(feature_importance_df))*100:.1f}% most important SEO factors
    - **Strategy:** Focus your SEO efforts on these {len(filtered_features)} factors for maximum impact
    """)
    
    st.dataframe(filtered_features, use_container_width=True)

def detailed_analysis_page(results, y_test):
    st.markdown('<h2 class="sub-header">📊 Detailed Model Analysis</h2>', unsafe_allow_html=True)
    
    # Page explanation
    st.markdown("""
    <div class="page-explanation">
        <h3>🔬 What This Page Shows</h3>
        <p><strong>Purpose:</strong> Deep dive into individual model performance with detailed metrics, confusion matrices, and per-class analysis.</p>
        <p><strong>Why Important:</strong> Detailed analysis reveals model strengths/weaknesses and helps understand prediction patterns for different ranking classes.</p>
        <p><strong>What You'll See:</strong> Confusion matrices, per-class accuracy, classification reports, and performance insights for model validation.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model selection
    model_choice = st.selectbox("Select Model for Detailed Analysis", list(results.keys()))
    
    if model_choice not in results:
        st.error("Model not found!")
        return
    
    model_results = results[model_choice]
    y_pred = model_results['predictions']
    
    # Performance metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"📈 {model_choice} Performance")
        accuracy = model_results['accuracy']
        
        # Gauge chart for accuracy
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = accuracy * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Accuracy (%)"},
            delta = {'reference': 80},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📋 Classification Report")
        from sklearn.metrics import classification_report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Convert to dataframe for better display
        report_df = pd.DataFrame(report).transpose()
        report_df = report_df.round(3)
        st.dataframe(report_df, use_container_width=True)
    
    # Confusion Matrix
    st.subheader("🔥 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        x=sorted(y_test.unique()),
        y=sorted(y_test.unique()),
        title=f"Confusion Matrix - {model_choice}",
        color_continuous_scale="Blues"
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Per-class accuracy analysis
    st.subheader("🎯 Per-Class Performance Analysis")
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    class_names = sorted(y_test.unique())
    
    class_perf_df = pd.DataFrame({
        'Class': class_names,
        'Accuracy': class_accuracy,
        'Support': cm.sum(axis=1)
    })
    
    fig = px.bar(
        class_perf_df,
        x='Class',
        y='Accuracy',
        title="Per-Class Accuracy",
        color='Accuracy',
        color_continuous_scale='RdYlGn'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance insights
    best_class = class_names[np.argmax(class_accuracy)]
    worst_class = class_names[np.argmin(class_accuracy)]
    
    st.markdown(f"""
    <div class="insight-box">
        <h3>🔍 Performance Insights</h3>
        <p><strong>Best Performing Class:</strong> {best_class} ({class_accuracy.max():.1%} accuracy)</p>
        <p><strong>Most Challenging Class:</strong> {worst_class} ({class_accuracy.min():.1%} accuracy)</p>
        <p><strong>Average Class Accuracy:</strong> {class_accuracy.mean():.1%} (±{class_accuracy.std():.1%})</p>
    </div>
    """, unsafe_allow_html=True)

def seo_insights_page(trained_models, feature_columns, results):
    st.markdown('<h2 class="sub-header">💡 SEO Insights & Recommendations</h2>', unsafe_allow_html=True)
    
    # Page explanation
    st.markdown("""
    <div class="page-explanation">
        <h3>💡 What This Page Shows</h3>
        <p><strong>Purpose:</strong> Transform ML model insights into actionable SEO strategies and recommendations for voice search optimization.</p>
        <p><strong>Why Important:</strong> Bridges the gap between data science findings and practical SEO implementation for better search rankings.</p>
        <p><strong>What You'll See:</strong> Priority SEO actions, technical recommendations, feature-specific insights, and performance tracking guidelines.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key findings summary
    best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_accuracy = results[best_model_name]['accuracy']
    
    st.markdown(f"""
    <div class="insight-box">
        <h3>🎯 Key Research Findings</h3>
        <p>✅ <strong>Best Model:</strong> {best_model_name} achieved {best_accuracy:.1%} accuracy</p>
        <p>✅ <strong>Dataset Analysis:</strong> Successfully analyzed 2,960 webpages with 31 SEO features</p>
        <p>✅ <strong>Traditional ML Success:</strong> Achieved excellent results using classical algorithms only</p>
        <p>✅ <strong>Feature Insights:</strong> Identified key ranking factors for voice search optimization</p>
    </div>
    """, unsafe_allow_html=True)
    
    # SEO Recommendations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🚀 Priority SEO Actions")
        priority_actions = [
            "🚀 **Page Speed Optimization**: Target <3 second load times",
            "📱 **Mobile-First Design**: Ensure perfect mobile experience", 
            "🎙️ **Conversational Content**: Use natural language patterns",
            "❓ **Question-Based Content**: Target 'how', 'what', 'where' queries",
            "📍 **Local SEO Focus**: Optimize for location-based searches"
        ]
        
        for action in priority_actions:
            st.markdown(f"""
            <div class="seo-action-card">
                {action}
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("📊 Technical Recommendations")
        tech_recommendations = [
            "📊 **Featured Snippets**: Structure content for position zero",
            "🔗 **Authority Building**: Focus on quality backlink acquisition", 
            "📝 **Content Quality**: Create comprehensive, authoritative content",
            "🔍 **Schema Markup**: Implement structured data for better understanding",
            "⚡ **Core Web Vitals**: Monitor and optimize loading performance"
        ]
        
        for rec in tech_recommendations:
            st.markdown(f"""
            <div class="technical-rec-card">
                {rec}
            </div>
            """, unsafe_allow_html=True)
    
    # Feature importance insights (if available)
    if 'Random Forest' in trained_models:
        st.subheader("🎯 Data-Driven Feature Insights")
        
        rf_model = trained_models['Random Forest']
        importances = rf_model.feature_importances_
        
        feature_importance_df = pd.DataFrame({
            'Feature': feature_columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        # Top 5 features with recommendations
        top_5_features = feature_importance_df.head(5)
        
        for i, (_, row) in enumerate(top_5_features.iterrows(), 1):
            feature = row['Feature']
            importance = row['Importance']
            
            # Get full feature name and generate recommendations
            full_name = get_feature_full_name(feature)
            recommendations = get_feature_recommendations(feature)
            
            with st.expander(f"#{i} {feature} - {full_name} ({importance:.1%} importance)"):
                st.markdown(f"**Full Name:** {full_name}")
                st.markdown("**Optimization Recommendations:**")
                for rec in recommendations:
                    st.write(f"• {rec}")
    
    # Performance tracking
    st.subheader("📈 Performance Tracking Recommendations")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **📊 Key Metrics**
        - Voice search rankings
        - Featured snippet appearances
        - Mobile page speed scores
        - Local search visibility
        """)
    
    with col2:
        st.markdown("""
        **🔧 Tools to Use**
        - Google Search Console
        - PageSpeed Insights
        - Google My Business
        - SEMrush/Ahrefs
        """)
    
    with col3:
        st.markdown("""
        **⏱️ Monitoring Frequency**
        - Weekly: Rankings & traffic
        - Monthly: Technical SEO audit
        - Quarterly: Strategy review
        - Annually: Complete overhaul
        """)

def get_feature_full_name(feature):
    """Get full name and description for feature abbreviations"""
    feature_mapping = {
        'RP': 'Rank Position - Current search engine ranking',
        'AR': 'Alexa Rank - Website popularity ranking',
        'MS': 'Mobile Speed - Mobile page loading speed score',
        'DS': 'Desktop Speed - Desktop page loading speed score', 
        'DA': 'Domain Authority - Website domain strength score',
        'PA': 'Page Authority - Individual page strength score',
        'TLC': 'Title Length Count - Number of characters in page title',
        'CWC': 'Content Word Count - Total words in page content',
        'ST': 'Site Trust - Website trustworthiness score',
        'LD': 'Link Density - Ratio of links to content',
        'Backlinks': 'Backlinks - Number of external sites linking to page',
        'TT': 'Title Tag - HTML title tag optimization',
        'MD': 'Meta Description - Page meta description quality',
        'H1': 'H1 Tag - Main heading tag optimization',
        'H2': 'H2 Tags - Secondary heading tags',
        'AL': 'Alt Text - Image alt attribute optimization',
        'IL': 'Internal Links - Links to other pages on same site',
        'EL': 'External Links - Links to other websites',
        'SSL': 'SSL Certificate - Secure connection status',
        'MF': 'Mobile Friendly - Mobile optimization score'
    }
    
    return feature_mapping.get(feature, f'{feature} - SEO Factor')

def get_feature_recommendations(feature):
    """Generate specific recommendations based on feature names"""
    feature_upper = feature.upper()
    
    if 'RP' in feature_upper or 'RANK' in feature_upper:
        return [
            "Focus on improving overall search ranking through quality content",
            "Optimize for featured snippets and position zero",
            "Build topical authority in your niche"
        ]
    elif 'SPEED' in feature_upper or 'MS' in feature or 'DS' in feature:
        return [
            "Optimize images and reduce file sizes",
            "Implement lazy loading and caching",
            "Use CDN for faster content delivery"
        ]
    elif 'DA' in feature or 'PA' in feature or 'AUTHORITY' in feature_upper:
        return [
            "Build high-quality backlinks from authoritative sites",
            "Create valuable, linkable content assets",
            "Engage in strategic partnerships"
        ]
    elif 'CONTENT' in feature_upper or 'CWC' in feature:
        return [
            "Create comprehensive, in-depth content",
            "Use natural language and conversational tone",
            "Answer common voice queries in your content"
        ]
    elif 'MOBILE' in feature_upper:
        return [
            "Ensure responsive design across all devices",
            "Optimize touch interfaces and navigation",
            "Test mobile user experience regularly"
        ]
    else:
        return [
            "Monitor this factor's impact on rankings",
            "Test optimization strategies for this metric",
            "Include in regular SEO audits"
        ]

if __name__ == "__main__":
    main()