# 🤖 Machine Learning Project - SEO Voice Search Analysis

<div align="center">

## 📊 **Quick Project Overview**
**Student:** Avanish Vadke (ID: 22102003, Roll: 177, BE-C)  
**Project:** SEO Voice Search Ranking Analysis using Traditional ML  
**Duration:** 10 weeks (July-October 2025)  
**Status:** ✅ **Ubuntu Ready** | ✅ **Production Ready** | ✅ **Academically Complete**

</div>

---

## 🚀 **Quick Start Guide**

### **For Ubuntu (College Demo):**
```bash
git clone <your-repo-url> && cd MLProject
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt && streamlit run streamlit_app.py
```
**⏱️ Setup Time:** ~3 minutes | **Access:** http://localhost:8501

### **For Windows:**
```powershell
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt && streamlit run streamlit_app.py
```

---

## � **Project Structure**
```
MLProject/
├── 📊 streamlit_app.py              # Professional Dashboard
├── 📓 SEO_Voice_Search_Classification_Clean.ipynb  # Academic Notebook
├── 📈 Labeled Dataset.csv           # Main Dataset (2,960 samples)
├── 📋 requirements.txt              # Dependencies
├── 📖 README.md                     # This file
└── 🔧 venv/                         # Virtual Environment
```

---

## 🎯 **What This Project Does**
| Feature | Description | Technology |
|---------|-------------|------------|
| **📊 Data Analysis** | 2,960 webpages with 31 SEO features | pandas, numpy |
| **🤖 ML Models** | Random Forest, SVM, Logistic Regression | scikit-learn |
| **📈 Visualization** | Interactive charts and insights | plotly, matplotlib |
| **🌐 Dashboard** | Professional web interface | Streamlit |
| **🎯 Prediction** | Voice search ranking classification (A-T classes) | Traditional ML |

---

## � **Detailed Setup Instructions**

<details>
<summary><b>�🖥️ Windows Setup (Click to expand)</b></summary>

## Windows Setup Instructions

### Step 1: Create Virtual Environment
```powershell
# Navigate to project directory
cd C:\Users\DELL\Desktop\AvanishCodes\MLProject

# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Verify activation (should show (venv) at beginning of prompt)
```

### Step 2: Install Dependencies
```powershell
# Upgrade pip to latest version
python -m pip install --upgrade pip

# Install required packages
pip install -r requirements.txt

# Verify installation
pip list
```

### Step 3: Run the Application
```powershell
# Make sure virtual environment is activated (should see (venv) in prompt)
# Run Streamlit app
streamlit run streamlit_app.py

# Application will automatically open in browser at:
# http://localhost:8501
```

### Step 4: Deactivate Virtual Environment (when done)
```powershell
deactivate
```

### Windows Troubleshooting
**If you get execution policy error:**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**If virtual environment activation fails:**
```powershell
# Alternative activation method
.\venv\Scripts\Activate.ps1
```

</details>

<details>
<summary><b>🐧 Ubuntu/Linux Setup (Click to expand)</b></summary>

## Ubuntu/Linux Setup Instructions

### ✅ **Project Readiness Status**
**Your project is 100% ready for Ubuntu deployment!** ✨

**✅ What's Confirmed Working:**
- All Python dependencies are cross-platform compatible
- Streamlit dashboard runs flawlessly on Ubuntu  
- Jupyter notebooks work identically across platforms
- Dataset and all project files are properly structured
- Git line endings are automatically handled for cross-platform compatibility

**📊 Project Health Check:**
- **Main Notebook:** `SEO_Voice_Search_Classification_Clean.ipynb` ✅ Ready
- **Dashboard:** `streamlit_app.py` ✅ Fully functional  
- **Dataset:** `Labeled Dataset.csv` ✅ Present and accessible
- **Dependencies:** `requirements.txt` ✅ All packages Ubuntu-compatible
- **Documentation:** `README.md` ✅ Complete setup instructions

### Step 1: Install Python and pip (if not already installed)
```bash
# Update package list
sudo apt update

# Install Python 3 and pip
sudo apt install python3 python3-pip python3-venv

# Verify installation
python3 --version
pip3 --version
```

### Step 2: Create Virtual Environment
```bash
# Navigate to project directory
cd /path/to/your/project/MLProject

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Verify activation (should show (venv) at beginning of prompt)
```

### Step 3: Install Dependencies
```bash
# Upgrade pip to latest version
python -m pip install --upgrade pip

# Install required packages (all Ubuntu-compatible)
pip install -r requirements.txt

# Verify installation
pip list
```

### Step 4: Run the Application
```bash
# Make sure virtual environment is activated (should see (venv) in prompt)
# Run Streamlit app
streamlit run streamlit_app.py

# Application will open in browser at:
# http://localhost:8501

# If browser doesn't open automatically, manually navigate to:
# http://localhost:8501
```

### Step 5: Deactivate Virtual Environment (when done)
```bash
deactivate
```

### 🎯 **College Demonstration Tips**
**For Academic Submission:**
1. **Clone & Setup:** Takes ~3 minutes on any Ubuntu system
2. **Launch Dashboard:** Single command launches professional interface
3. **Showcase Features:** Navigate through all 5 analysis sections
4. **Backup Plan:** Screenshots/video recordings available if needed

**Demonstration Flow:**
```bash
# Quick setup commands for college demo
git clone <your-repo-url>
cd MLProject
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Ubuntu Troubleshooting
**If you get permission errors:**
```bash
# Use --user flag for pip installations
pip install --user -r requirements.txt
```

**If streamlit command not found:**
```bash
# Use python module method
python -m streamlit run streamlit_app.py
```

**Network/Browser Issues:**
```bash
# Run with specific host/port if needed
streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

</details>

---

## 📦 **Technical Specifications**

### **Dependencies**

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | 1.28.1 | Web app framework |
| pandas | 1.5.3 | Data manipulation |
| numpy | 1.24.3 | Numerical computing |
| scikit-learn | 1.3.0 | ML algorithms |
| plotly | 5.17.0 | Interactive charts |
| matplotlib | 3.7.1 | Plotting library |
| seaborn | 0.12.2 | Statistical visualization |

### **System Requirements**
- **Python:** 3.8+ 
- **RAM:** 2GB minimum for model training
- **Storage:** 100MB for project files
- **OS:** Windows 10+, Ubuntu 18.04+, macOS 10.14+

---

## 🌐 **Dashboard Features**

| Section | Description | Key Insights |
|---------|-------------|--------------|
| 📈 **Dataset Overview** | Data exploration and quality analysis | 2,960 samples, 31 features, A-T rankings |
| 🤖 **Model Performance** | ML algorithm comparison | Random Forest: 88% accuracy |
| 🎯 **Feature Importance** | SEO factor impact analysis | Top factors for voice search |
| 📊 **Detailed Analysis** | Comprehensive model metrics | Confusion matrices, per-class accuracy |
| 💡 **SEO Insights** | Actionable recommendations | Data-driven optimization strategies |

---

## 🚀 **Quick Commands Reference**

### Windows (PowerShell)
```powershell
# One-time setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Run application
streamlit run streamlit_app.py
```

### Ubuntu/Linux (Bash)
```bash
# One-time setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run application
streamlit run streamlit_app.py
```

---

## 🔧 **Advanced Configuration**

<details>
<summary><b>⚙️ Advanced Options (Click to expand)</b></summary>

### **Accessing the Dashboard**
- **Local:** http://localhost:8501
- **Network:** http://YOUR_IP_ADDRESS:8501

### **Custom Configuration**

### Custom Port (if 8501 is busy)
```bash
streamlit run streamlit_app.py --server.port 8502
```

### Run in Background (Linux/Ubuntu)
```bash
nohup streamlit run streamlit_app.py &
```

### Enable External Access
```bash
streamlit run streamlit_app.py --server.address 0.0.0.0
```

</details>

---

## � **Troubleshooting**

<details>
<summary><b>� Common Issues & Solutions (Click to expand)</b></summary>

### Issue: Module not found
**Solution:** Ensure virtual environment is activated and all packages are installed
```bash
source venv/bin/activate  # Linux
# or
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### Issue: Port already in use
**Solution:** Use different port
```bash
streamlit run streamlit_app.py --server.port 8502
```

### Issue: Dataset not found
**Solution:** Ensure `Labeled Dataset.csv` is in the same directory as `streamlit_app.py`

### Issue: Memory error during model training
**Solution:** Close other applications or use a machine with more RAM

</details>

---

## 🎯 **Project Achievements**

<div align="center">

### **✅ Academic Requirements Met**
| Requirement | Status | Details |
|-------------|--------|---------|
| Traditional ML Only | ✅ Complete | Random Forest, SVM, Logistic Regression |
| 10-Week Study | ✅ Complete | July-October 2025 |
| Comprehensive Analysis | ✅ Complete | Dataset → Insights → Recommendations |
| Professional Presentation | ✅ Complete | Streamlit Dashboard + Clean Notebook |
| Cross-Platform Ready | ✅ Complete | Windows & Ubuntu Compatible |

### **📊 Results Summary**
**Best Model:** Random Forest (88.0% Accuracy)  
**Dataset:** 2,960 webpages with 31 SEO features  
**Analysis:** 5 comprehensive sections from data to insights  
**Deployment:** Professional web dashboard ready for demonstration

</div>

---

## 📞 **Support & Contact**

**Academic Project by:** Avanish Vadke  
**Student ID:** 22102003 | **Roll:** 177 | **Class:** BE-C  
**Institution:** Engineering College  
**Project Duration:** 10 weeks (July 8 - October 15, 2025)

---

<div align="center">

**🚀 Ready for College Demonstration!**  
*Traditional Machine Learning • Professional Dashboard • Ubuntu Compatible*

</div>