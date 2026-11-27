import pandas as pd 
import matplotlib.pyplot as plt    #for 10. data visualization
pd.set_option("display.float_format", "{:,.6f}".format)  # Configure the display format for floating-point numbers

# ==================================================
# 1. Initial Data Exploration (1000 Rows)
# ==================================================

print("\n=== 1. Initial Data Exploration ===")

# Load the first 1000 rows of the dataset
df = pd.read_csv("data/HI-Small_Trans.csv", nrows=1000)

# Display the first five rows
print(df.head())

# Display all column names
print(df.columns)

# Display the dimensions of the dataset
print(df.shape)

# Display data types and non-null counts
df.info()

# Count the number of transactions in each class
print(df["Is Laundering"].value_counts())

# Calculate the percentage of each class
print(df["Is Laundering"].value_counts(normalize=True) * 100)



# ==================================================
# 2. Full Dataset Class Distribution
# ==================================================

print("\n=== 2. Full Dataset Class Distribution ===")

# Load only the target column from the full dataset
labels = pd.read_csv(
    "data/HI-Small_Trans.csv",
    usecols=["Is Laundering"]
)

# Count the total number of transactions
print("Total transactions:", len(labels))

# Count transactions in each class
print(labels["Is Laundering"].value_counts())

# Calculate the percentage of each class
print(labels["Is Laundering"].value_counts(normalize=True) * 100)



# ==================================================
# 3. Missing Value Analysis
# ==================================================

print("\n=== 3. Missing Value Analysis ===")

# Initialize the missing value counter
missing_counts = pd.Series(0, index=df.columns)

# Read the full dataset in chunks of 100,000 rows
for chunk in pd.read_csv(
    "data/HI-Small_Trans.csv",
    chunksize=100000
):
    # Accumulate missing values for each column
    missing_counts += chunk.isnull().sum()

# Display missing values in each column
print(missing_counts)



# ==================================================
# 4. Duplicate Data Analysis
# ==================================================

print("\n=== 4. Duplicate Data Analysis ===")

# Load the full dataset
full_df = pd.read_csv(
    "data/HI-Small_Trans.csv",
    dtype={"From Bank": str, "To Bank": str}
)

# Count duplicate rows
duplicate_count = full_df.duplicated().sum()

# Display the number of duplicate rows
print("Duplicate rows:", duplicate_count)



# ==================================================
# 5. Transaction Amount Analysis
# ==================================================

print("\n=== 5. Transaction Amount Analysis ===")

# Display descriptive statistics for transaction amounts
print(full_df["Amount Paid"].describe())



# ==================================================
# 6. Currency Distribution
# ==================================================

print("\n=== 6. Currency Distribution ===")
# Display all unique payment currencies
print(full_df["Payment Currency"].unique())

# Count the number of payment currency types
print("Number of payment currencies:",
      full_df["Payment Currency"].nunique())

# Count transactions for each payment currency
print(full_df["Payment Currency"].value_counts())



# ==================================================
# 7. Amount Statistics by Currency and Class
# ==================================================

print("\n=== 7. Amount Statistics by Currency and Class ===")

# Group transactions by currency and laundering status
amount_stats = full_df.groupby(
    ["Payment Currency", "Is Laundering"]
)["Amount Paid"].describe()

# Display the descriptive statistics
print(amount_stats.to_string())



# ==================================================
# 8. Payment Format Analysis
# ==================================================

print("\n=== 8. Payment Format Analysis ===")

# Display all unique payment formats
print(full_df["Payment Format"].unique())

# Count transactions for each payment format
print(full_df["Payment Format"].value_counts())

# Count transactions by payment format and laundering status
payment_stats = full_df.groupby(
    ["Payment Format", "Is Laundering"]
).size()

# Display the results
print(payment_stats.to_string())



# Calculate the laundering rate for each payment format
payment_rates = full_df.groupby(
    "Payment Format"
)["Is Laundering"].mean() * 100

# Sort the laundering rates in descending order
payment_rates = payment_rates.sort_values(ascending=False)

# Display the laundering rates
print("\nLaundering rate by payment format (%):")
print(payment_rates)



# ==================================================
# 9. Temporal Analysis
# ==================================================

print("\n=== 9. Temporal Analysis ===")

# Convert timestamps to datetime format
full_df["Timestamp"] = pd.to_datetime(full_df["Timestamp"])

# Extract the hour of each transaction
full_df["Hour"] = full_df["Timestamp"].dt.hour

# Count transactions by hour
print(full_df["Hour"].value_counts().sort_index())

# Calculate the laundering rate by hour
hourly_rates = full_df.groupby("Hour")["Is Laundering"].mean() * 100

print("\nLaundering rate by hour (%):")
print(hourly_rates)



# ==================================================
# 10. Data Visualization
# ==================================================

print("\n=== 10. Data Visualization ===")

# 1. Plot the class distribution
class_counts = full_df["Is Laundering"].value_counts()

plt.bar(["Normal", "Laundering"], class_counts)

plt.title("Class Distribution")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions (Log Scale)")

plt.yscale("log")   # just to make it clearer
plt.savefig("result/class_distribution.png", dpi=300)
plt.show()

# 2.Plot the transaction amount distribution in US Dollars
usd_df = full_df[full_df["Payment Currency"] == "US Dollar"]

normal_amounts = usd_df[usd_df["Is Laundering"] == 0]["Amount Paid"]
laundering_amounts = usd_df[usd_df["Is Laundering"] == 1]["Amount Paid"]

plt.figure()

plt.boxplot([normal_amounts, laundering_amounts], 
            tick_labels=["Normal", "Laundering"],
            showfliers=False)

plt.yscale("log")
plt.title("Transaction Amount Distribution (USD)")
plt.xlabel("Transaction Class")
plt.ylabel("Amount Paid (USD, Log Scale)")

plt.savefig("result/amount_distribution.png", dpi=300)
plt.show()

# 3. Plot the laundering rate by payment format
plt.figure()

plt.bar(payment_rates.index, payment_rates.values)

plt.title("Laundering Rate by Payment Format")
plt.xlabel("Payment Format")
plt.ylabel("Laundering Rate (%)")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("result/payment_format_rates.png", dpi=300)
plt.show()

# 4. Plot the laundering rate by hour
plt.figure()

plt.plot(hourly_rates.index, hourly_rates.values, marker="o")

plt.title("Laundering Rate by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Laundering Rate (%)")

plt.xticks(range(24))
plt.grid(True)
plt.tight_layout()

plt.savefig("result/hourly_rates.png", dpi=300)
plt.show()