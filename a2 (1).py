import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
# ------------------------------------------------
# TITLE
# ------------------------------------------------
st.title("🛒 E-Commerce Product Sales Predictor")
st.markdown("Predict monthly units sold based on product and marketing features.")
# ------------------------------------------------
# DATASET
# ------------------------------------------------
data = {
    "ProductName":      ["Earbuds","Smartwatch","Phone Case","Charger","Laptop Bag",
                         "Keyboard","Mouse","Webcam","Monitor Stand","USB Hub",
                         "Headphones","Tablet Cover","Power Bank","LED Strip","Speaker",
                         "Desk Lamp","Stylus Pen","Screen Cleaner","Cable Organizer","Mousepad",
                         "Tripod","Ring Light","SD Card","Card Reader","Cooling Pad",
                         "Laptop Stand","Wrist Rest","Foot Rest","Chair Cushion","Desk Mat"],
    "Price_INR":        [1299,4999,399,799,1599,2499,999,3499,1199,1099,
                         2999,699,1999,599,3999,899,449,299,349,499,
                         1499,2199,799,649,1299,1799,599,799,1099,1599],
    "DiscountPercent":  [10,15,5,20,10,12,18,8,25,30,
                         20,10,15,35,10,22,5,40,28,15,
                         12,18,20,25,10,8,30,22,18,12],
    "CustomerRating":   [4.2,4.5,3.8,4.0,4.3,4.6,4.1,4.4,3.9,3.7,
                         4.5,3.6,4.2,3.8,4.7,4.0,3.5,3.9,4.1,4.3,
                         4.0,4.4,4.2,3.8,4.1,4.5,3.7,3.9,4.0,4.2],
    "NumReviews":       [320,850,120,430,275,920,380,610,190,145,
                         780,95,520,88,1050,210,72,145,180,295,
                         165,440,310,125,220,580,98,155,195,340],
    "AdSpend_INR":      [5000,15000,2000,8000,6000,12000,7000,11000,4000,3500,
                         10000,2500,9000,1500,18000,4500,1800,1200,2800,5500,
                         3800,9500,6500,3000,4800,11500,2200,3200,4200,7000],
    "StockAvailable":   [150,80,300,200,120,90,180,70,160,220,
                         100,250,110,350,60,190,280,400,320,210,
                         140,75,230,260,170,85,310,240,200,130],
    "UnitsSold":        [420,310,180,560,290,480,350,270,200,165,
                         390,145,440,120,520,225,98,175,210,330,
                         195,360,280,155,240,400,130,185,220,370]
}
df = pd.DataFrame(data)
st.subheader("🛍️ Product Dataset")
st.dataframe(df)
# ------------------------------------------------
# PREPROCESSING
# ------------------------------------------------
st.subheader("🔧 Data Preprocessing")
st.write("**Missing Values:**")
st.write(df.isnull().sum())
st.write("**Duplicate Rows:**", df.duplicated().sum())
df = df.drop_duplicates()
df = df.drop(["ProductName"], axis=1)
# Effective Price after discount
df["EffectivePrice"] = df["Price_INR"] * (1 - df["DiscountPercent"] / 100)
st.write("**Cleaned + Processed Data:**")
st.dataframe(df)
# ------------------------------------------------
# FEATURE ENGINEERING
# ------------------------------------------------
st.subheader("⚙️ Feature Engineering")
# Marketing Efficiency = Ad Spend per Review
df["AdPerReview"] = df["AdSpend_INR"] / (df["NumReviews"] + 1)
# Popularity Score = Rating x log(Reviews)
df["PopularityScore"] = df["CustomerRating"] * np.log1p(df["NumReviews"])
st.write("**New Features:** `AdPerReview`, `PopularityScore`, `EffectivePrice`")
st.dataframe(df[["EffectivePrice","AdPerReview","PopularityScore","UnitsSold"]].head(10))
# ------------------------------------------------
# VISUALIZATION
# ------------------------------------------------
st.subheader("📊 Data Visualizations")
fig1, ax1 = plt.subplots()
ax1.scatter(df["EffectivePrice"], df["UnitsSold"], color="#e74c3c", alpha=0.7)
ax1.set_xlabel("Effective Price (INR)")
ax1.set_ylabel("Units Sold")
ax1.set_title("Price vs Units Sold")
st.pyplot(fig1)
col1, col2 = st.columns(2)
with col1:
    fig2, ax2 = plt.subplots()
    ax2.scatter(df["AdSpend_INR"], df["UnitsSold"], color="#3498db", alpha=0.7)
    ax2.set_xlabel("Ad Spend (INR)")
    ax2.set_ylabel("Units Sold")
    ax2.set_title("Ad Spend vs Sales")
    st.pyplot(fig2)
with col2:
    fig3, ax3 = plt.subplots()
    ax3.scatter(df["CustomerRating"], df["UnitsSold"], color="#2ecc71", alpha=0.7)
    ax3.set_xlabel("Customer Rating")
    ax3.set_ylabel("Units Sold")
    ax3.set_title("Rating vs Sales")
    st.pyplot(fig3)
fig4, ax4 = plt.subplots()
ax4.hist(df["UnitsSold"], bins=7, color="#9b59b6", edgecolor="white")
ax4.set_title("Units Sold Distribution")
ax4.set_xlabel("Units Sold")
st.pyplot(fig4)
st.subheader("🔗 Correlation Matrix")
st.dataframe(df.corr(numeric_only=True))
# ------------------------------------------------
# OUTLIER DETECTION
# ------------------------------------------------
st.subheader("📦 Outlier Detection")
fig5, ax5 = plt.subplots()
ax5.boxplot([df["UnitsSold"], df["AdSpend_INR"]/100],
            labels=["Units Sold", "Ad Spend (÷100)"])
ax5.set_title("Outliers Check")
st.pyplot(fig5)
# ------------------------------------------------
# MODEL TRAINING
# ------------------------------------------------
st.subheader("🤖 Model Training")
X = df.drop("UnitsSold", axis=1)
y = df["UnitsSold"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=21)
st.write(f"Training samples: **{len(X_train)}** | Test samples: **{len(X_test)}**")
model = LinearRegression()
model.fit(X_train, y_train)
st.success("✅ Model Trained Successfully!")
# ------------------------------------------------
# EVALUATION
# ------------------------------------------------
st.subheader("📈 Model Evaluation")
y_pred = model.predict(X_test)
mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
col1, col2, col3 = st.columns(3)
col1.metric("MAE",  f"{mae:.2f}")
col2.metric("MSE",  f"{mse:.2f}")
col3.metric("RMSE", f"{rmse:.2f}")
fig6, ax6 = plt.subplots()
ax6.plot(range(len(y_test)), y_test.values, label="Actual",    marker="o", color="blue")
ax6.plot(range(len(y_pred)), y_pred,         label="Predicted", marker="x", color="red")
ax6.set_title("Actual vs Predicted Units Sold")
ax6.legend()
st.pyplot(fig6)
# ------------------------------------------------
# USER INPUT & PREDICTION
# ------------------------------------------------
st.subheader("🎯 Predict Units Sold")
col1, col2 = st.columns(2)
with col1:
    price        = st.slider("Product Price (INR)",     100, 10000, 1500)
    discount     = st.slider("Discount (%)",            0,   50,    15)
    rating       = st.slider("Customer Rating",         1.0, 5.0,   4.0)
with col2:
    reviews      = st.slider("Number of Reviews",       0,   2000,  300)
    ad_spend     = st.slider("Ad Spend (INR)",          500, 25000, 7000)
    stock        = st.slider("Stock Available (units)", 10,  500,   150)
if st.button("🛒 Predict Sales"):
    eff_price      = price * (1 - discount / 100)
    ad_per_review  = ad_spend / (reviews + 1)
    popularity     = rating * np.log1p(reviews)
    input_df = pd.DataFrame([[price, discount, rating, reviews, ad_spend,
                               stock, eff_price, ad_per_review, popularity]],
                            columns=X.columns)
    pred = model.predict(input_df)[0]
    pred = max(0, pred)
    st.success(f"📦 Predicted Units Sold: **{pred:.0f} units/month**")
    if pred > 400:
        st.info("🔥 High-demand product!")
    elif pred > 200:
        st.info("📈 Moderate seller")
    else:
        st.warning("📉 Low sales predicted — review pricing or ad strategy")    