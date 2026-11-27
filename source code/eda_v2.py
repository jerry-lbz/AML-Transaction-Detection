import pandas as pd 
import matplotlib.pyplot as plt    #for 10. data visualization
pd.set_option("display.float_format", "{:,.6f}".format)  # Configure the display format for floating-point numbers

# ==================================================
# 1. Data Loading and Overview
# ==================================================

print("\n=== 1. Data Loading and Overview ===")

# Load the full dataset
full_df = pd.read_csv(
    "data/HI-Small_Trans.csv",
    dtype={"From Bank": str, "To Bank": str}
)

# Display the dataset structure
print(full_df.head())
print(full_df.shape)
full_df.info()



# ==================================================
# 2. Full Dataset Class Distribution
# ==================================================

print("\n=== 2. Full Dataset Class Distribution ===")

# Count transactions by class
class_counts = full_df["Is Laundering"].value_counts()
print(class_counts)

# Calculate the percentage of each class
print(class_counts / class_counts.sum() * 100)



# ==================================================
# 3. Missing Value Analysis
# ==================================================

print("\n=== 3. Missing Value Analysis ===")

# Count missing values in each column
print(full_df.isnull().sum())


# ==================================================
# 4. Duplicate Data Analysis
# ==================================================

print("\n=== 4. Duplicate Data Analysis ===")

# Count duplicate rows
duplicate_count = full_df.duplicated().sum()

print("Duplicate rows:", duplicate_count)



# ==================================================
# 5. Currency Distribution
# ==================================================

print("\n=== 5. Currency Distribution ===")

# Count the number of payment currencies
print("Number of payment currencies:",
      full_df["Payment Currency"].nunique())

# Count transactions by payment currency
print(full_df["Payment Currency"].value_counts())

# Count transactions by currency and laundering status
currency_counts = full_df.groupby(
    ["Payment Currency", "Is Laundering"]
).size()

print(currency_counts)



# ==================================================
# 6. Transaction Amount Analysis by Currency
# ==================================================

print("\n=== 6. Transaction Amount Analysis by Currency ===")

# Calculate transaction amount statistics for each currency
currency_amount_stats = full_df.groupby(
    "Payment Currency"
)["Amount Paid"].describe()

print(currency_amount_stats)



# ==================================================
# 7. Amount Statistics by Currency and Class
# ==================================================

print("\n=== 7. Laundering Amount Analysis by Currency and Class ===")

# Compare amount statistics by currency and class
amount_stats = full_df.groupby(
    ["Payment Currency", "Is Laundering"]
)["Amount Paid"].describe()

print(amount_stats)

# Calculate total transaction amounts by currency and class
amount_totals = full_df.groupby(
    ["Payment Currency", "Is Laundering"]
)["Amount Paid"].sum()

print("\nTotal transaction amounts by currency and class:")
print(amount_totals)



# ==================================================
# 8. Payment Format Analysis
# ==================================================

print("\n=== 8. Payment Format Analysis ===")

# Count transactions by payment format
print(full_df["Payment Format"].value_counts())

# Count transactions by payment format and class
payment_stats = full_df.groupby(
    ["Payment Format", "Is Laundering"]
).size()

print(payment_stats)

# Calculate and sort laundering rates by payment format
payment_rates = full_df.groupby(
    "Payment Format"
)["Is Laundering"].mean() * 100

payment_rates = payment_rates.sort_values(ascending=False)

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

plt.bar(["Normal", "Laundering"], class_counts.sort_index())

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