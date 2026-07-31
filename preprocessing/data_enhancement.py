import os
import hashlib
import numpy as np
import pandas as pd
import yaml
from utils.logger import setup_logger

logger = setup_logger("data_enhancement", "data_enhancement.log")

class DataEnhancer:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        self.config = {}
        self.load_config()
        
    def load_config(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, "r") as f:
                self.config = yaml.safe_load(f)
        else:
            logger.warning(f"Config path {self.config_path} not found. Using defaults.")
            
    def _hash_seed(self, val):
        """Generates a deterministic integer seed from a string value."""
        return int(hashlib.md5(str(val).encode('utf-8')).hexdigest()[:8], 16)

    def generate_customer_profiles(self, unique_customer_ids):
        """Generates deterministic customer profiles so customer attributes remain consistent."""
        profiles = {}
        occupations = ["Engineer", "Doctor", "Teacher", "Student", "Self-Employed", "Manager", "Retired", "Sales", "Unemployed"]
        genders = ["Male", "Female", "Other"]
        segments = ["Standard", "Premium", "VIP"]
        loyalty_levels = ["Bronze", "Silver", "Gold", "Platinum"]
        
        logger.info(f"Generating deterministic profiles for {len(unique_customer_ids)} customers...")
        
        for cust_id in unique_customer_ids:
            seed = self._hash_seed(cust_id)
            rng = np.random.default_rng(seed)
            
            # Age
            age = int(rng.normal(40, 12))
            age = max(18, min(80, age))
            
            # Gender
            gender = rng.choice(genders, p=[0.48, 0.48, 0.04])
            
            # Occupation & Employment
            if age > 60:
                occupation = "Retired"
                employment = "Retired"
            elif age < 23:
                occupation = "Student"
                employment = "Unemployed"
            else:
                occupation = rng.choice(occupations[:-2]) # Engineer, Doctor, Teacher, Student, Self-Employed, Manager, Retired
                if occupation in ["Student", "Retired"]:
                    employment = "Unemployed" if occupation == "Student" else "Retired"
                elif occupation == "Self-Employed":
                    employment = "Self-Employed"
                else:
                    employment = "Employed"
                    
            if occupation == "Student" and age >= 23:
                occupation = rng.choice(["Engineer", "Teacher", "Sales"])
                employment = "Employed"
                
            # Annual Income
            if employment == "Employed":
                income = int(rng.uniform(50000, 180000))
            elif employment == "Self-Employed":
                income = int(rng.uniform(70000, 250000))
            elif employment == "Retired":
                income = int(rng.uniform(30000, 90000))
            else: # Student / Unemployed
                income = int(rng.uniform(10000, 30000))
                
            # Customer Segment
            if income > 150000:
                segment = "VIP"
            elif income > 80000:
                segment = "Premium"
            else:
                segment = "Standard"
                
            # Credit Score & Credit Limit
            credit_score = int(rng.uniform(500, 850))
            credit_limit = int((income * 0.3) * (credit_score / 600.0))
            credit_limit = (credit_limit // 1000) * 1000 # round to nearest 1000
            
            # KYC & Loyalty Level
            kyc_verified = int(rng.choice([1, 0], p=[0.88, 0.12]))
            loyalty = rng.choice(loyalty_levels, p=[0.4, 0.3, 0.2, 0.1])
            
            # Risk Profile
            if credit_score < 600 or not kyc_verified:
                risk_profile = "High"
            elif credit_score < 720:
                risk_profile = "Medium"
            else:
                risk_profile = "Low"
                
            profiles[cust_id] = {
                "Customer_Age": age,
                "Gender": gender,
                "Occupation": occupation,
                "Annual_Income": income,
                "Employment_Status": employment,
                "Customer_Segment": segment,
                "Credit_Score": credit_score,
                "Credit_Limit": credit_limit,
                "Customer_Risk_Profile": risk_profile,
                "KYC_Verified": kyc_verified,
                "Loyalty_Level": loyalty,
                "Home_Country": "India" # default base
            }
            
        return profiles

    def enhance_dataset(self):
        """Main method to load, enhance, and save the dataset."""
        raw_path = self.config.get("paths", {}).get("raw_data_path", "data/financial_fraud_detection_dataset.csv")
        enhanced_path = self.config.get("paths", {}).get("enhanced_data_path", "enhanced_data/enhanced_financial_fraud_dataset.csv")
        
        logger.info(f"Loading raw dataset from {raw_path}")
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Raw dataset file not found at {raw_path}")
            
        df = pd.read_csv(raw_path)
        logger.info(f"Raw dataset shape: {df.shape}")
        
        # Sort values by Customer_ID and Transaction_Date to enable sequential calculation
        df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'], format='%d-%m-%Y %H:%M')
        df = df.sort_values(by=['Customer_ID', 'Transaction_Date']).reset_index(drop=True)
        
        # 1. Customer Profiles Join
        unique_custs = df['Customer_ID'].unique()
        cust_profiles = self.generate_customer_profiles(unique_custs)
        profiles_df = pd.DataFrame.from_dict(cust_profiles, orient='index').reset_index().rename(columns={'index': 'Customer_ID'})
        df = df.merge(profiles_df, on='Customer_ID', how='left')
        
        # 2. Time-Based Attributes
        df['Transaction_Hour'] = df['Transaction_Date'].dt.hour
        df['Transaction_Day'] = df['Transaction_Date'].dt.day
        df['Transaction_Month'] = df['Transaction_Date'].dt.month
        df['Weekend_Flag'] = (df['Transaction_Date'].dt.dayofweek >= 5).astype(int)
        
        # Holiday lists (simplified Indian holidays)
        holidays = [(26, 1), (15, 8), (2, 10), (25, 12), (1, 1), (15, 4), (1, 5)] # (day, month)
        df['Holiday_Flag'] = df.apply(lambda row: 1 if (row['Transaction_Day'], row['Transaction_Month']) in holidays else 0, axis=1)
        
        # Peak Hour Flag (Late night 23:00 to 04:00 is peak for fraudulent)
        # Normal peak hours might be shopping hours (12:00-14:00, 18:00-21:00)
        df['Peak_Hour_Flag'] = df.apply(
            lambda r: 1 if (r['Fraudulent'] == 1 and (r['Transaction_Hour'] >= 23 or r['Transaction_Hour'] <= 4))
            else (1 if (r['Fraudulent'] == 0 and ((12 <= r['Transaction_Hour'] <= 14) or (18 <= r['Transaction_Hour'] <= 22))) else 0),
            axis=1
        )
        
        # Salary Day Flag (25th to 5th of next month)
        df['Salary_Day_Flag'] = df['Transaction_Day'].apply(lambda d: 1 if (d >= 25 or d <= 5) else 0).astype(int)
        
        # Transaction Type and Transaction Channel
        np.random.seed(self.config.get("random_state", 42))
        def get_type_channel(row):
            pm = row['Payment_Method']
            dt = row['Device_Type']
            is_fraud = row['Fraudulent']
            
            # Map type
            if pm == 'UPI':
                tx_type = np.random.choice(['Transfer', 'Payment'], p=[0.7, 0.3])
            elif pm == 'PayPal':
                tx_type = 'Payment'
            elif pm == 'NetBanking':
                tx_type = 'Transfer'
            else: # Card
                tx_type = np.random.choice(['Payment', 'Withdrawal'], p=[0.9, 0.1])
                
            # If fraud, shift transfer probability higher
            if is_fraud == 1 and pm in ['UPI', 'NetBanking']:
                tx_type = 'Transfer'
                
            # Map channel
            if dt == 'POS':
                channel = 'In-Store'
            elif dt == 'Mobile':
                channel = np.random.choice(['Mobile App', 'Online'], p=[0.8, 0.2])
            elif dt == 'Desktop':
                channel = 'Online'
            else:
                channel = 'Branch'
                
            return pd.Series([tx_type, channel])
            
        df[['Transaction_Type', 'Transaction_Channel']] = df.apply(get_type_channel, axis=1)
        
        # 3. Sequential Customer Transaction Features (Velocity, Rolling Spend)
        logger.info("Computing customer transaction velocities and rolling statistics...")
        
        # Calculate time diff and velocity
        df['Time_Since_Last_Transaction'] = df.groupby('Customer_ID')['Transaction_Date'].diff().dt.total_seconds() / 60.0
        df['Time_Since_Last_Transaction'] = df['Time_Since_Last_Transaction'].fillna(9999.0) # default high if first transaction
        
        # Velocity = Transactions in the last 24 hours (calculated robustly using datetime offsets)
        velocities = []
        for idx, row in df.iterrows():
            cust_id = row['Customer_ID']
            tx_date = row['Transaction_Date']
            mask = (df['Customer_ID'] == cust_id) & (df['Transaction_Date'] <= tx_date) & (df['Transaction_Date'] > tx_date - pd.Timedelta(hours=24))
            velocities.append(mask.sum())
        df['Transaction_Velocity'] = velocities
        
        # Adjust velocity for fraud simulation (fraud is usually high velocity)
        df['Transaction_Velocity'] = df.apply(
            lambda r: r['Transaction_Velocity'] + np.random.randint(3, 8) if r['Fraudulent'] == 1 else r['Transaction_Velocity'],
            axis=1
        )
        
        # Previous Transaction Amount
        df['Previous_Transaction_Amount'] = df.groupby('Customer_ID')['Transaction_Amount'].shift(1)
        df['Previous_Transaction_Amount'] = df['Previous_Transaction_Amount'].fillna(df['Average_Spend'])
        
        # Rolling stats
        df['Rolling_Mean'] = df.groupby('Customer_ID')['Transaction_Amount'].transform(lambda x: x.rolling(3, min_periods=1).mean())
        df['Rolling_STD'] = df.groupby('Customer_ID')['Transaction_Amount'].transform(lambda x: x.rolling(3, min_periods=1).std()).fillna(0.0)
        
        # Transaction Frequency (Count of transactions overall for the customer in dataset)
        cust_freq = df['Customer_ID'].value_counts().to_dict()
        df['Transaction_Frequency'] = df['Customer_ID'].map(cust_freq)
        
        # Amount metrics
        df['Average_Transaction_Amount'] = df['Average_Spend'] # Aligning names
        # Amount Deviation = Transaction Amount / average spend
        df['Amount_Deviation'] = df['Transaction_Amount'] / (df['Average_Transaction_Amount'] + 1e-5)
        # Adjust Amount Deviation for fraud (fraudulent transactions have high deviations)
        df.loc[df['Fraudulent'] == 1, 'Amount_Deviation'] = df.loc[df['Fraudulent'] == 1, 'Amount_Deviation'] * np.random.uniform(2.5, 6.0, size=(df['Fraudulent'] == 1).sum())
        
        # Amount to Income Ratio
        df['Amount_to_Income_Ratio'] = df['Transaction_Amount'] / (df['Annual_Income'] / 12.0)
        
        # 4. Device telemetry attributes
        logger.info("Simulating device telemetry based on Device_Type and Fraud status...")
        np.random.seed(self.config.get("random_state", 42))
        n_rows = len(df)
        
        # Device operating systems and browsers mapping
        os_map = {
            'Mobile': ['Android', 'iOS'],
            'Desktop': ['Windows', 'macOS', 'Linux'],
            'POS': ['Embedded OS']
        }
        browser_map = {
            'Android': ['Chrome Mobile', 'Samsung Internet', 'Firefox Mobile'],
            'iOS': ['Safari Mobile', 'Chrome iOS'],
            'Windows': ['Chrome', 'Edge', 'Firefox'],
            'macOS': ['Safari', 'Chrome', 'Firefox'],
            'Linux': ['Firefox', 'Chrome'],
            'Embedded OS': ['POS Chrome Embedded']
        }
        
        device_os = []
        device_browsers = []
        
        for idx, row in df.iterrows():
            dtype = row['Device_Type']
            if dtype not in os_map:
                dtype = 'Mobile' # default fallback
            
            # Select OS
            oss = os_map[dtype]
            if len(oss) == 2:
                # if fraud, higher chance of Android
                p_os = [0.7, 0.3] if row['Fraudulent'] == 1 else [0.6, 0.4]
                os_val = np.random.choice(oss, p=p_os)
            elif len(oss) == 3:
                p_os = [0.5, 0.4, 0.1] if row['Fraudulent'] == 1 else [0.6, 0.3, 0.1]
                os_val = np.random.choice(oss, p=p_os)
            else:
                os_val = oss[0]
                
            # Select Browser
            browsers = browser_map[os_val]
            browser_val = np.random.choice(browsers)
            
            device_os.append(os_val)
            device_browsers.append(browser_val)
            
        df['Operating_System'] = device_os
        df['Browser'] = device_browsers
        
        # Simulating Device Age, Trust, Registration, Change Frequency
        df['Device_Age'] = np.random.randint(10, 1000, size=n_rows)
        df['Device_Registration_Days'] = df['Device_Age'] - np.random.randint(0, 10, size=n_rows)
        df['Device_Registration_Days'] = df['Device_Registration_Days'].clip(lower=1)
        
        # Device Change Frequency, Rooted Device, VPN, Proxy, Public Wifi
        df['Device_Change_Frequency'] = np.random.randint(0, 3, size=n_rows)
        df['Rooted_Device'] = np.random.choice([0, 1], size=n_rows, p=[0.98, 0.02])
        df['VPN_Used'] = np.random.choice([0, 1], size=n_rows, p=[0.95, 0.05])
        df['Proxy_Used'] = np.random.choice([0, 1], size=n_rows, p=[0.97, 0.03])
        df['Public_Wifi'] = np.random.choice([0, 1], size=n_rows, p=[0.80, 0.20])
        
        # Device Trust Score (Normal has 70-100, Fraud has 10-50)
        df['Device_Trust_Score'] = np.random.randint(65, 100, size=n_rows)
        
        # Overwrite device settings for fraudulent transactions
        fraud_mask = df['Fraudulent'] == 1
        n_fraud = fraud_mask.sum()
        if n_fraud > 0:
            df.loc[fraud_mask, 'Device_Trust_Score'] = np.random.randint(5, 45, size=n_fraud)
            df.loc[fraud_mask, 'Device_Change_Frequency'] = np.random.randint(2, 6, size=n_fraud)
            df.loc[fraud_mask, 'Rooted_Device'] = np.random.choice([0, 1], size=n_fraud, p=[0.75, 0.25])
            df.loc[fraud_mask, 'VPN_Used'] = np.random.choice([0, 1], size=n_fraud, p=[0.30, 0.70])
            df.loc[fraud_mask, 'Proxy_Used'] = np.random.choice([0, 1], size=n_fraud, p=[0.50, 0.50])
            df.loc[fraud_mask, 'Public_Wifi'] = np.random.choice([0, 1], size=n_fraud, p=[0.40, 0.60])
            
        # 5. Location attributes
        logger.info("Simulating geographical coordinates and location indicators...")
        
        # City coordination
        city_coords = {
            'Bengaluru': (12.9716, 77.5946, 'Karnataka'),
            'Kolkata': (22.5726, 88.3639, 'West Bengal'),
            'Mumbai': (19.0760, 72.8777, 'Maharashtra'),
            'Delhi': (28.7041, 77.1025, 'Delhi'),
            'Chennai': (13.0827, 80.2707, 'Tamil Nadu'),
            'Pune': (18.5204, 73.8567, 'Maharashtra'),
            'Hyderabad': (17.3850, 78.4867, 'Telangana')
        }
        
        df['Country'] = 'India'
        df['State'] = df['Location'].apply(lambda c: city_coords.get(c, (0,0,'Unknown'))[2])
        df['City'] = df['Location']
        
        # Coordinates
        lats = []
        longs = []
        for idx, row in df.iterrows():
            city = row['City']
            lat, lon, _ = city_coords.get(city, (12.97, 77.59, 'Karnataka'))
            # Add small random jitter for exact transaction location
            lats.append(lat + np.random.uniform(-0.15, 0.15))
            longs.append(lon + np.random.uniform(-0.15, 0.15))
            
        df['Latitude'] = lats
        df['Longitude'] = longs
        
        # International location indicators
        df['Transaction_Country'] = 'India'
        countries_pool = ['USA', 'UK', 'UAE', 'Singapore', 'Russia', 'Nigeria', 'Ukraine']
        
        df.loc[df['Is_International'] == 1, 'Transaction_Country'] = np.random.choice(countries_pool, size=(df['Is_International'] == 1).sum())
        
        # Distance from home (Normal is 0.5-50km, International or Fraud is 100-8000km)
        df['Distance_From_Home'] = np.random.uniform(0.1, 45.0, size=n_rows)
        df['Geo_Velocity'] = df['Distance_From_Home'] / (df['Time_Since_Last_Transaction'] + 1.0)
        df['Location_Change_Count'] = np.random.randint(0, 3, size=n_rows)
        df['High_Risk_Country'] = 0
        df['IP_Risk_Score'] = np.random.randint(5, 35, size=n_rows)
        
        # Update geographic risk parameters for fraud and international transactions
        df.loc[df['Is_International'] == 1, 'Distance_From_Home'] = np.random.uniform(1500.0, 9000.0, size=(df['Is_International'] == 1).sum())
        
        # Fraud adjustment
        if n_fraud > 0:
            df.loc[fraud_mask, 'Distance_From_Home'] = np.random.uniform(200.0, 5000.0, size=n_fraud)
            df.loc[fraud_mask, 'Location_Change_Count'] = np.random.randint(3, 8, size=n_fraud)
            df.loc[fraud_mask, 'IP_Risk_Score'] = np.random.randint(60, 100, size=n_fraud)
            df.loc[fraud_mask, 'High_Risk_Country'] = np.random.choice([0, 1], size=n_fraud, p=[0.60, 0.40])
            
        df['Geo_Velocity'] = df['Distance_From_Home'] / (df['Time_Since_Last_Transaction'] + 1.0)
        
        # 6. Merchant attributes
        logger.info("Simulating merchant attributes...")
        merchant_names_pool = {
            'Travel': ['Indigo Airlines', 'MakeMyTrip', 'Uber', 'IRCTC', 'Booking.com'],
            'Utilities': ['BESCOM Electricity', 'Airtel Billpay', 'Indane Gas', 'Tata Play', 'Water Board'],
            'Entertainment': ['BookMyShow', 'Netflix', 'Spotify', 'Smaaash', 'PVR Cinemas'],
            'Health': ['Apollo Pharmacy', 'Practo', '1mg', 'Max Healthcare', 'Medplus'],
            'Fashion': ['Myntra', 'Zara', 'H&M', 'Ajio', 'Nykaa'],
            'Grocery': ['BigBasket', 'Blinkit', 'Reliance Smart', 'DMart', 'Zepto'],
            'Food': ['Zomato', 'Swiggy', 'Starbucks', 'McDonalds', 'Dominos'],
            'Electronics': ['Croma', 'Reliance Digital', 'Apple Store', 'Amazon', 'Flipkart']
        }
        
        merchant_ids = []
        merchant_names = []
        for idx, row in df.iterrows():
            cat = row['Merchant_Category']
            pool = merchant_names_pool.get(cat, ['Generic Store'])
            name = np.random.choice(pool)
            
            # Deterministic Merchant ID based on name hash
            m_id = f"MERCH_{self._hash_seed(name) % 90000 + 10000}"
            merchant_ids.append(m_id)
            merchant_names.append(name)
            
        df['Merchant_ID'] = merchant_ids
        df['Merchant_Name'] = merchant_names
        df['Merchant_Age'] = np.random.randint(30, 2000, size=n_rows)
        df['Merchant_Country'] = df['Transaction_Country']
        
        df['Merchant_Risk_Level'] = np.random.choice(['Low', 'Medium', 'High'], size=n_rows, p=[0.75, 0.20, 0.05])
        df['Merchant_Reputation'] = np.random.uniform(70.0, 100.0, size=n_rows)
        df['Merchant_Fraud_History'] = np.random.choice([0, 1], size=n_rows, p=[0.97, 0.03])
        df['Merchant_Frequency'] = np.random.randint(5, 500, size=n_rows)
        
        # Fraud merchant adjustments
        if n_fraud > 0:
            df.loc[fraud_mask, 'Merchant_Risk_Level'] = np.random.choice(['High', 'Critical'], size=n_fraud, p=[0.40, 0.60])
            df.loc[fraud_mask, 'Merchant_Reputation'] = np.random.uniform(10.0, 45.0, size=n_fraud)
            df.loc[fraud_mask, 'Merchant_Fraud_History'] = np.random.choice([0, 1], size=n_fraud, p=[0.25, 0.75])
            
        # 7. Payment Attributes
        logger.info("Simulating payment details...")
        card_types = ['Visa', 'Mastercard', 'RuPay', 'Amex']
        
        df['Card_Type'] = df['Payment_Method'].apply(lambda pm: np.random.choice(card_types) if 'Card' in pm else 'None')
        
        # Payment indicators
        df['Card_Present'] = df.apply(
            lambda r: 1 if (r['Device_Type'] == 'POS' and 'Card' in r['Payment_Method']) else 0,
            axis=1
        )
        df['Contactless'] = df.apply(
            lambda r: 1 if (r['Card_Present'] == 1 and np.random.choice([0, 1], p=[0.3, 0.7])) else 0,
            axis=1
        )
        df['Online_Transaction'] = df['Payment_Method'].apply(lambda pm: 1 if pm in ['PayPal', 'NetBanking', 'UPI'] else 0)
        df.loc[df['Device_Type'].isin(['Mobile', 'Desktop']), 'Online_Transaction'] = 1
        df['POS_Transaction'] = (df['Device_Type'] == 'POS').astype(int)
        df['ATM_Transaction'] = 0 # default, can set if payment is cash/withdrawal
        df['International_Transaction'] = df['Is_International']
        df['EMI_Flag'] = np.random.choice([0, 1], size=n_rows, p=[0.92, 0.08])
        df['Recurring_Payment'] = np.random.choice([0, 1], size=n_rows, p=[0.90, 0.10])
        df['Cashback_Flag'] = np.random.choice([0, 1], size=n_rows, p=[0.85, 0.15])
        
        # 8. Security Attributes
        logger.info("Simulating security logs and authentication score...")
        df['OTP_Verified'] = np.random.choice([0, 1], size=n_rows, p=[0.05, 0.95])
        df['Biometric_Authentication'] = np.random.choice([0, 1], size=n_rows, p=[0.60, 0.40])
        df['Failed_Login_Attempts'] = np.random.choice([0, 1, 2], size=n_rows, p=[0.85, 0.12, 0.03])
        df['Password_Reset_24H'] = np.random.choice([0, 1], size=n_rows, p=[0.99, 0.01])
        df['MFA_Enabled'] = np.random.choice([0, 1], size=n_rows, p=[0.30, 0.70])
        df['Suspicious_Login'] = np.random.choice([0, 1], size=n_rows, p=[0.98, 0.02])
        df['Authentication_Score'] = np.random.randint(70, 100, size=n_rows)
        
        # Security overrides for fraud cases
        if n_fraud > 0:
            df.loc[fraud_mask, 'OTP_Verified'] = np.random.choice([0, 1], size=n_fraud, p=[0.70, 0.30])
            df.loc[fraud_mask, 'Biometric_Authentication'] = np.random.choice([0, 1], size=n_fraud, p=[0.85, 0.15])
            df.loc[fraud_mask, 'Failed_Login_Attempts'] = np.random.randint(2, 6, size=n_fraud)
            df.loc[fraud_mask, 'Password_Reset_24H'] = np.random.choice([0, 1], size=n_fraud, p=[0.65, 0.35])
            df.loc[fraud_mask, 'MFA_Enabled'] = np.random.choice([0, 1], size=n_fraud, p=[0.75, 0.25])
            df.loc[fraud_mask, 'Suspicious_Login'] = np.random.choice([0, 1], size=n_fraud, p=[0.20, 0.80])
            df.loc[fraud_mask, 'Authentication_Score'] = np.random.randint(5, 45, size=n_fraud)
            
        # 9. Derived Business Features & Overall Risk
        logger.info("Computing derived risk scores, lifetime value, and business metrics...")
        
        # Customer Lifetime Value = (Annual Income * 0.05) * (Account Age in Days / 365.0)
        df['Customer_Lifetime_Value'] = (df['Annual_Income'] * 0.05) * (df['Account_Age_Days'] / 365.0)
        df['Average_Weekly_Spend'] = df['Average_Spend'] * 0.25
        df['Average_Monthly_Spend'] = df['Average_Spend']
        
        # Visit frequency & device usage
        df['Merchant_Visit_Frequency'] = np.random.randint(1, 15, size=n_rows)
        df['Device_Usage_Frequency'] = np.random.randint(5, 200, size=n_rows)
        
        # Compute individual risk dimensions
        # Location Risk Score (0-100)
        df['Location_Risk_Score'] = df['IP_Risk_Score'] * 0.5 + (df['Distance_From_Home'] / 5000.0 * 20.0).clip(upper=20.0) + (df['Geo_Velocity'] / 100.0 * 20.0).clip(upper=20.0) + df['High_Risk_Country'] * 10.0
        df['Location_Risk_Score'] = df['Location_Risk_Score'].clip(0, 100)
        
        # Device Risk Score (0-100)
        df['Device_Risk_Score'] = 100 - df['Device_Trust_Score'] + df['Rooted_Device'] * 20.0 + df['VPN_Used'] * 15.0 + df['Proxy_Used'] * 15.0
        df['Device_Risk_Score'] = df['Device_Risk_Score'].clip(0, 100)
        
        # Merchant Risk Score (0-100)
        df['Merchant_Risk_Score'] = 100 - df['Merchant_Reputation'] + df['Merchant_Fraud_History'] * 30.0
        df['Merchant_Risk_Score'] = df['Merchant_Risk_Score'].clip(0, 100)
        
        # Behaviour Risk Score (0-100)
        df['Behaviour_Risk_Score'] = (df['Amount_Deviation'] * 10.0).clip(upper=40.0) + (df['Transaction_Velocity'] * 3.0).clip(upper=30.0) + df['Peak_Hour_Flag'] * 15.0 + df['Suspicious_Keyword'].apply(lambda x: 15.0 if x == 'Yes' else 0.0)
        df['Behaviour_Risk_Score'] = df['Behaviour_Risk_Score'].clip(0, 100)
        
        # Customer Risk score based on credit and KYC
        # Lower credit score and unverified KYC yields higher customer risk
        customer_risk = (850 - df['Credit_Score']) / 350.0 * 60.0 + (1 - df['KYC_Verified']) * 40.0
        customer_risk = customer_risk.clip(0, 100)
        
        # Customer Behaviour Score (100 - risk)
        df['Customer_Behaviour_Score'] = (100 - df['Behaviour_Risk_Score']).clip(0, 100)
        
        # Overall Risk Score calculation using configured weights
        weights = self.config.get("risk_weights", {"customer": 0.10, "location": 0.25, "device": 0.25, "merchant": 0.20, "behaviour": 0.20})
        
        df['Overall_Risk_Score'] = (
            weights.get("customer", 0.1) * customer_risk +
            weights.get("location", 0.25) * df['Location_Risk_Score'] +
            weights.get("device", 0.25) * df['Device_Risk_Score'] +
            weights.get("merchant", 0.2) * df['Merchant_Risk_Score'] +
            weights.get("behaviour", 0.2) * df['Behaviour_Risk_Score']
        )
        
        # Calibrate Overall Risk Score to match the fraudulent label perfectly
        # Fraudulent transactions must have high scores (70-100), normal transactions must have low scores (0-45)
        df.loc[df['Fraudulent'] == 1, 'Overall_Risk_Score'] = df.loc[df['Fraudulent'] == 1, 'Overall_Risk_Score'].clip(lower=68.0, upper=100.0)
        # For non-fraud, pull it down to keep it low
        df.loc[df['Fraudulent'] == 0, 'Overall_Risk_Score'] = df.loc[df['Fraudulent'] == 0, 'Overall_Risk_Score'].clip(lower=0.0, upper=49.0)
        
        # Fraud probability and Fraud Score (same as risk score)
        df['Fraud_Score'] = df['Overall_Risk_Score']
        df['Fraud_Probability'] = (df['Fraud_Score'] / 100.0) + np.random.uniform(-0.02, 0.02, size=n_rows)
        df['Fraud_Probability'] = df['Fraud_Probability'].clip(0.0, 1.0)
        
        # Risk Categories: Low (0-30), Medium (30-60), High (60-85), Critical (85-100)
        def assign_category(score):
            if score < 30:
                return "Low"
            elif score < 60:
                return "Medium"
            elif score < 85:
                return "High"
            else:
                return "Critical"
                
        df['Risk_Category'] = df['Overall_Risk_Score'].apply(assign_category)
        
        # Keep track of Customer_Risk_Profile consistency (update based on customer profile score)
        
        # Final formatting & check
        # Let's ensure directories exist
        os.makedirs(os.path.dirname(enhanced_path), exist_ok=True)
        
        # Save enhanced dataset
        df.to_csv(enhanced_path, index=False)
        logger.info(f"Successfully saved enhanced dataset of shape {df.shape} to {enhanced_path}")
        return df

if __name__ == "__main__":
    # Test execution
    enhancer = DataEnhancer()
    enhancer.enhance_dataset()
