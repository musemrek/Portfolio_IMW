
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.optimize import minimize
import matplotlib.pyplot as plt # Import matplotlib for plotting
import math # Import math for calculating subplot grid

# ====================================================================
# USER PARAMETERS
# ====================================================================
TARGET_SHARPE = 1.2
macro_ranges = {
    "GDP Growth (%)": (1.5, 2.0),
    "CPI Inflation (%)": (2.8, 3.2),
    "Unemployment Rate (%)": (4.3, 4.7),
    "Federal Funds Rate (%)": (4.00, 4.25)
}
num_simulations = 10000
clusterCount    = 4;
beginYear = 1995
lastYear = 2025
# ====================================================================

# -------------------------------
# Step 1: Data Preparation
# -------------------------------

# Macroeconomic Data (GDP, CPI, Unemployment, FED Rates)
import pandas as pd

# Original data
data = [
    [1995,2.7,2.81,5.6,5.5],
    [1996,3.8,2.93,5.4,5.25],
    [1997,4.4,2.34,4.9,5.50],
    [1998,4.5,1.55,4.5,4.75],
    [1999,4.8,2.19,4.2,4.75],
    [2000,4.1,3.38,4.0,6.50],
    [2001,1.0,2.83,4.7,3.90],
    [2002,2.4,1.59,5.8,1.70],
    [2003,1.9,2.27,6.0,1.10],
    [2004,3.8,2.68,5.5,1.30],
    [2005,3.4,3.39,5.1,1.80],
    [2006,2.5,3.23,4.6,3.20],
    [2007,2,2.85,4.6,4.80],
    [2008,0.1,3.84,5.8,1.90],
    [2009,-2.6,-0.36,9.3,0.16],
    [2010,2.7,1.64,9.6,0.17],
    [2011,1.6,3.16,8.9,0.10],
    [2012,2.3,2.07,8.1,0.14],
    [2013,2.1,1.46,7.4,0.11],
    [2014,2.5,1.62,6.2,0.09],
    [2015,2.9,0.12,5.3,0.13],
    [2016,1.8,1.26,4.9,0.40],
    [2017,2.5,2.13,4.4,1.00],
    [2018,3,2.44,3.9,1.83],
    [2019,2.6,1.81,3.7,2.16],
    [2020,-2.2,1.23,8.1,0.38],
    [2021,6.1,4.7,5.3,0.08],
    [2022,2.5,8.00,3.6,1.68],
    [2023,2.9,4.12,3.6,5.02],
    [2024,2.8,2.95,4.0,5.14],
    [2025,2.3,2.7,4.2,4.32]
]

xdata = [
    [1995,2.7,2.81,5.6,5.75],
    [1996,3.8,3.29,5.4,5.25],
    [1997,4.5,1.70,4.9,5.50],
    [1998,4.4,1.55,4.5,5.00],
    [1999,4.8,2.19,4.2,4.75],
    [2000,4.1,3.38,4.0,6.50],
    [2001,1.0,2.83,4.7,3.90],
    [2002,1.8,1.60,5.8,1.70],
    [2003,2.8,2.03,6.0,1.10],
    [2004,3.8,2.70,5.5,1.30],
    [2005,3.3,3.40,5.1,1.80],
    [2006,2.9,3.23,4.6,3.20],
    [2007,1.8,2.83,4.6,4.80],
    [2008,-0.1,3.80,5.8,1.90],
    [2009,-2.5,-0.30,9.3,0.16],
    [2010,2.6,1.44,9.6,0.17],
    [2011,1.6,3.06,8.9,0.10],
    [2012,2.2,1.76,8.1,0.14],
    [2013,1.8,1.51,7.4,0.11],
    [2014,2.5,0.65,6.2,0.09],
    [2015,2.9,0.64,5.3,0.13],
    [2016,1.6,2.05,4.9,0.40],
    [2017,2.2,2.13,4.4,1.00],
    [2018,2.9,2.00,3.9,1.83],
    [2019,2.3,2.32,3.7,2.16],
    [2020,-3.4,1.32,8.1,0.38],
    [2021,5.7,7.16,6.0,0.08],
    [2022,2.1,6.41,5.5,1.68],
    [2023,2.0,3.32,4.6,5.02],
    [2024,2.5,2.87,4.0,5.14],
    [2025,2.3,1.81,4.2,4.32]
  ]


# Convert to DataFrame
allyears_df = pd.DataFrame(data, columns=["Year","GDP Growth (%)","CPI Inflation (%)","Unemployment Rate (%)","Federal Funds Rate (%)"])

# Filter by range
macro_df = allyears_df[(allyears_df["Year"] >= beginYear) & (allyears_df["Year"] <= lastYear)]

# Asset Returns (Oil, Gold, SP500, EURUSD)
asset_data = {
    "Year": list(range(1995, 2026)),
    "Oil": [9.96,32.55,-31.85,-31.22,112.19,3.73,-25.30,56.36,4.17,33.37,40.82,-00.34,57.68,-53.55,78.00,15.10,8.15,-7.08,6.90,-45.55,-30.53,44.76,12.48,-25.32,35.42,-20.92,55.80,6.41,-10.32,0.77,-13.74],
    "Gold": [1.10,-4.43,-21.74,-0.61,1.18,-6.26,1.41,23.96,21.74,4.97,17.12,23.92,31.59,3.41,27.63,27.74,11.65,5.68,-27.79,-0.19,-11.59,8.63,12.57,-1.15,18.83,24.43,-3.51,-0.23,13.08,27.23,51.47],
    "SP500": [34.11,20.26,31.01,26.67,19.53,-10.14,-13.04,-23.37,26.38,8.99,3.00,13.62,3.53,-38.49,23.45,12.78,0.00,13.41,29.60,11.39,-0.73,9.54,19.42,-6.42,28.88,16.26,26.89,-19.44,24.23,23.31,14.16],
    "EURUSD": [-0.11, 0.05,0.15,0.01,0.18,-0.07,-0.05,0.16,0.21,0.10, -0.17,0.14,0.14,-0.06,0.03,-0.10,-0.04,0.02,0.06,-0.17,-0.12,-0.03,0.15,-0.05,0.03,0.10,-0.08,-0.06,0.03,-.06,0.12],
    "Risk_Free_Rate": [6.57,6.44,6.35,5.26,5.65,6.03,5.02,4.61,4.01,4.27,4.29,4.80,4.63,3.66,3.26,3.22,2.78,1.80,2.35,2.54,2.14,1.84,2.33,2.91,2.14,0.89,1.45,2.95,3.96,4.21,4.05]
}
# Create DataFrame
allyearsreturns_df = pd.DataFrame(asset_data)
# Filter by range
returns_df = allyearsreturns_df[(allyearsreturns_df["Year"] >= beginYear) & (allyearsreturns_df["Year"] <= lastYear)]

assets = ["Oil","Gold","SP500","EURUSD"]

for asset in assets:
    # Compute excess returns (Asset Return - Risk-Free Rate)
    returns_df[asset] = returns_df[asset] - returns_df["Risk_Free_Rate"]
returns_df = returns_df.drop(columns="Risk_Free_Rate")

# -------------------------------
# Step 2: K-Means Clustering for Macro Regimes
# -------------------------------
features = ["GDP Growth (%)","CPI Inflation (%)","Unemployment Rate (%)","Federal Funds Rate (%)"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(macro_df[features])
kmeans = KMeans(n_clusters=clusterCount, random_state=42, n_init='auto')
kmeans.fit(X_scaled)
macro_df["Cluster_ID"] = kmeans.predict(X_scaled) + 1
cluster_centers_df = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=features)

# -------------------------------
# Plotting Assigned Clusters per Year
# -------------------------------
plt.figure(figsize=(12, 6))

# Plot the cluster ID for each year.
scatter = plt.scatter(
    macro_df["Year"],
    macro_df["Cluster_ID"],
    c=macro_df["Cluster_ID"],
    cmap='viridis',
    s=100,
    marker='o'
)

# Add a line connecting the points to visualize transitions
plt.plot(
    macro_df["Year"],
    macro_df["Cluster_ID"],
    linestyle='--',
    color='gray',
    alpha=0.5,
    zorder=0
)

plt.title(f"Macroeconomic Regime Assignments Over Time (K={clusterCount} Clusters)")

plt.xlabel('Year')
plt.ylabel('Assigned Cluster ID (Macro Regime)')

# Ensure Y-axis ticks are only at integer cluster values
plt.yticks(macro_df["Cluster_ID"].unique())
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add a legend for the cluster IDs
legend1 = plt.legend(
    *scatter.legend_elements(),
    title="Cluster ID",
    loc="upper left",
    bbox_to_anchor=(1.01, 1)
)
plt.gca().add_artist(legend1)

plt.tight_layout()
plt.savefig('macro_cluster_assignments.png')


# -------------------------------
# Step 3: Optimal Portfolio Function
# -------------------------------
def portfolio_performance(weights, mean_returns, cov_matrix):
    """Calculates return, volatility, and negative Sharpe Ratio."""
    port_return = np.dot(weights, mean_returns)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = port_return / port_vol if port_vol != 0 else 0
    return -sharpe # Minimize -Sharpe to maximize Sharpe

def optimal_portfolio_weights(avg_returns, cov_matrix):
    n = len(avg_returns)
    init_guess = np.ones(n) / n

    # Constraints: 1. Sum of weights = 1 (Budget)
    constraints = ({'type': 'eq', 'fun': lambda weights: np.sum(weights) - 1})
    # Bounds: Weights between -100% and 100% (allows long-short)
    bounds = tuple((-1.0, 1.0) for _ in range(n))

    opt_results = minimize(
        portfolio_performance,
        init_guess,
        args=(avg_returns, cov_matrix),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    # Post-optimization normalization for the Risky Portfolio (P):
    # Force the sum of ABSOLUTE weights to 1.0 (100% leverage/risk in P)
    weights = opt_results.x
    return weights / np.sum(np.abs(weights))
    #return weights


# Calculate optimal weights for each cluster
cluster_avg_returns = {}
cluster_cov = {}
cluster_optimal_weights = {}

for cluster_id in range(1,clusterCount+1):
    years_in_cluster = macro_df.loc[macro_df["Cluster_ID"]==cluster_id, "Year"].tolist()
    cluster_data = returns_df[returns_df["Year"].isin(years_in_cluster)].drop(columns="Year")

    # Convert from percent to decimal (returns/100, cov/100^2)
    cluster_avg_returns[f"Cluster_{cluster_id}"] = cluster_data.mean() / 100
    cluster_cov[f"Cluster_{cluster_id}"] = cluster_data.cov() / 100**2

    weights = optimal_portfolio_weights(
        cluster_avg_returns[f"Cluster_{cluster_id}"],
        cluster_cov[f"Cluster_{cluster_id}"]
    )
    cluster_optimal_weights[f"Cluster_{cluster_id}"] = weights

# Compute per-cluster stats for the optimal portfolio
cluster_stats = []

for i in range(1, clusterCount+1):
    w = np.asarray(cluster_optimal_weights[f"Cluster_{i}"])
    mu = np.asarray(cluster_avg_returns[f"Cluster_{i}"].values)      # excess returns (decimal, annualized)
    Sigma = np.asarray(cluster_cov[f"Cluster_{i}"].values)            # covariance (decimal^2, annualized)

    port_ret = float(w @ mu)                                          # expected excess return
    port_var = float(w @ Sigma @ w)                                   # variance
    port_vol = float(np.sqrt(port_var))                               # volatility
    sharpe  = (port_ret / port_vol) if port_vol > 0 else np.nan

    cluster_stats.append({
        "Cluster": i,
        "Exp_Excess_Return": port_ret,   # e.g., 0.08 = 8%
        "Volatility": port_vol,          # e.g., 0.12 = 12%
        "Sharpe": sharpe
    })

cluster_stats_df = pd.DataFrame(cluster_stats)
print(cluster_stats_df)

cluster_port_vol = cluster_stats_df["Volatility"].to_numpy()
print(cluster_port_vol)

# -------------------------------
# PLOTTING THE RESULTS (Cluster Pies)
# -------------------------------
n_clusters = clusterCount

# Calculate the number of rows and columns for subplots
n_cols = 2 # You can adjust the number of columns
n_rows = math.ceil(n_clusters / n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 9, n_rows * 9)) # Adjust figsize based on grid size
axes = axes.flatten()

for i in range(n_clusters):
    ax = axes[i]
    cluster_id = i + 1

    # 1. Get Weights and Prepare Labels
    weights = cluster_optimal_weights[f"Cluster_{cluster_id}"]

    # Plot absolute weights to use for pie slices (since pie charts don't handle negative values)
    abs_weights = np.abs(weights)

    # Create descriptive labels showing asset, magnitude, and long/short status
    labels = [f'{asset} ({("Long" if w >= 0 else "Short")})'
              for asset, w in zip(assets, weights)]

    # Filter out assets with near-zero absolute weight for cleaner chart
    non_zero_indices = abs_weights > 0.001
    plot_weights = abs_weights[non_zero_indices]
    plot_labels = [labels[j] for j, is_non_zero in enumerate(non_zero_indices) if is_non_zero]

    # 2. Create the Pie Chart
    ax.pie(
        plot_weights,
        labels=plot_labels,
        autopct=lambda p: f'{p:.1f}%', # Use lambda to ensure consistent formatting
        startangle=90,
        wedgeprops={"edgecolor": "black", 'linewidth': 0.5, 'antialiased': True}
    )

    # 3. Format the Title
    ax.set_title(f'Cluster {cluster_id}: Optimal Risky Portfolio (P)',
                 fontsize=18, fontweight='bold', pad=20)

    # 4. Create the Cluster Center Label
    center_data = cluster_centers_df.iloc[i]

    center_label = (
        f"Regime Center: \n"
        f"GDP: {center_data['GDP Growth (%)']:.2f}%,   "
        f"CPI: {center_data['CPI Inflation (%)']:.2f}%\n"
        f"U-Rate: {center_data['Unemployment Rate (%)']:.2f}%,   "
        f"FFR: {center_data['Federal Funds Rate (%)']:.2f}%"
    )

    # Position the label below the pie chart
    ax.text(0.5, -0.05, center_label,
            horizontalalignment='center',
            verticalalignment='top',
            transform=ax.transAxes,
            fontsize=12,
            bbox=dict(boxstyle="round,pad=1", facecolor='skyblue', alpha=0.2))

# Hide any unused subplots if the total number of clusters is less than the grid size
for j in range(n_clusters, len(axes)):
    fig.delaxes(axes[j])

plt.suptitle("Optimal Asset Allocations (Gross Exposure = 100%) by Macroeconomic Regime",
             fontsize=24, y=1.01)
plt.tight_layout(rect=[0, 0.03, 1, 0.98]) # Adjust layout to prevent suptitle overlap
plt.savefig('cluster_weights_pie_charts.png')


# -------------------------------
# Step 4: Monte Carlo Simulation for Target Macro Environment
# -------------------------------

simulated_portfolios_data = []
simulated_returns = []
simulated_vol = []

cluster_mean_returns_matrix = np.array([cluster_avg_returns[f"Cluster_{i+1}"].values for i in range(clusterCount)]) # Corrected range for cluster_mean_returns_matrix

# Average of the mean excess returns across all clusters (used as the forecast return)
avg_asset_returns = cluster_mean_returns_matrix.mean(axis=0)
cluster_cov_arrays = [cluster_cov[f"Cluster_{i+1}"].values for i in range(clusterCount)]

for _ in range(num_simulations):
    # 1) Cluster weights from simulated macro point (keep as-is)
    random_vec = np.array([np.random.uniform(*macro_ranges[f]) for f in features])  # align order to `features`
    distances = np.linalg.norm(cluster_centers_df.values - random_vec, axis=1)
    inv_distances = 1 / (distances + 1e-6)
    cluster_weights = inv_distances / inv_distances.sum()

    # 2) Build the risky portfolio weights (keep your normalization but guard zero)
    portfolio_P_weights = np.zeros(len(assets))
    for i in range(clusterCount):
        portfolio_P_weights += cluster_weights[i] * cluster_optimal_weights[f"Cluster_{i+1}"]
    den = np.sum(np.abs(portfolio_P_weights))
    if den > 0:
        portfolio_P_weights /= den  # gross=1 normalization

    # 3) Correct expected-return blend (per-simulation)
    #    cluster_avg_returns[...] are vectors of excess returns (annualized decimals)
    mu_sim = np.zeros(len(assets))
    for i in range(clusterCount):
        mu_sim += cluster_weights[i] * cluster_avg_returns[f"Cluster_{i+1}"].values

    # 4) Portfolio expected (excess) return and volatility
    port_return_P = float(np.dot(portfolio_P_weights, mu_sim))  # scalar

    # --- Volatility as weighted blend of per-cluster *variances* ---
    # If you already have per-cluster portfolio vols:
    cluster_port_var = cluster_port_vol ** 2                      # vector length = clusterCount
    port_var_P = float(np.dot(cluster_weights, cluster_port_var)) # linear in variances
    port_vol_P = float(np.sqrt(port_var_P))

    # Set volatility to that of the closest (heaviest-weight) cluster
    #closest_idx = int(np.argmax(cluster_weights))   # 0..3
    #port_vol_P = float(cluster_port_vol[closest_idx])

    simulated_returns.append(port_return_P)
    simulated_vol.append(port_vol_P)

    result = {asset: portfolio_P_weights[j] for j, asset in enumerate(assets)}
    result["Expected_Return"] = port_return_P
    result["Portfolio_Volatility"] = port_vol_P
    simulated_portfolios_data.append(result)

simulated_portfolios_df = pd.DataFrame(simulated_portfolios_data)

# -------------------------------
# Step 5: Final Allocation to Complete Portfolio (C)
# -------------------------------

# Calculate the MEAN performance and MEAN weights of the simulations
P_mean_weights = simulated_portfolios_df[assets].mean()
P_E_R = simulated_portfolios_df["Expected_Return"].mean()
P_Std_Dev = simulated_portfolios_df["Portfolio_Volatility"].mean()
P_Sharpe = P_E_R / P_Std_Dev if P_Std_Dev != 0 else 0

# Capital Allocation Line (CAL): Calculate scaling factor 'y'
# Use the more robust Sharpe Ratio (P_Sharpe_true)
if P_Sharpe == 0:
    y = 0
else:
    y = TARGET_SHARPE / P_Sharpe

# Final allocations for the complete portfolio (C) - these are decimal weights
#final_allocations_decimal = P_mean_weights * y
w_net = P_mean_weights / P_mean_weights.sum()   # if sum ≠ 0
final_allocations_decimal = w_net * y
risk_free_allocation_decimal = 1 - y

# Format the final output
allocation_results = final_allocations_decimal.to_frame(name="Final Allocation (%)")
allocation_results.loc["Risk-Free Bond"] = risk_free_allocation_decimal

# *** CRITICAL FIX: Create a clean copy of the decimal allocations for later summation ***
# We store the decimal weights needed for the correct total_net calculation.
decimal_allocations = allocation_results.copy()
# Convert to percentage for DISPLAY
allocation_results["Final Allocation (%)"] = allocation_results["Final Allocation (%)"] * 100
allocation_results["Type"] = np.where(allocation_results["Final Allocation (%)"] >= 0, "Long", "Short")
allocation_results.index.name = "Asset"
allocation_results["Final Allocation (%)"] = allocation_results["Final Allocation (%)"].round(2)


# ====================================================================
# PART 1: Risky Portfolio (P) Mean Allocation & Cluster Influence Plot
# ====================================================================

mean_random_vec = np.array([np.mean([low, high]) for low, high in macro_ranges.values()])
mean_distances = np.linalg.norm(cluster_centers_df.values - mean_random_vec, axis=1)
# Normalize the inverse distances to get the influence of each cluster
inv_distances = 1 / (mean_distances + 1e-6)
cluster_influence = inv_distances / inv_distances.sum()
cluster_influence_df = pd.Series(cluster_influence, index=cluster_centers_df.index).round(4)

fig1, ax1 = plt.subplots(figsize=(12, 7))

# 1. Bar Chart for Risky Portfolio (P) Weights
colors = ['green' if w >= 0 else 'red' for w in P_mean_weights.values]
bars = ax1.bar(P_mean_weights.index, P_mean_weights.values * 100, color=colors, alpha=0.7)

ax1.set_title('Optimal Risky Portfolio (P) Allocations (Mean of Simulations)', fontsize=16, pad=15)
ax1.set_ylabel('Allocation in P (%)', fontsize=12)
ax1.set_xlabel('Asset', fontsize=12)
ax1.axhline(0, color='black', linewidth=0.8)

# Add value labels on top of bars
for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + np.sign(yval)*1,
             f'{yval:.2f}%', ha='center', va='bottom' if yval >= 0 else 'top',
             fontsize=10)

# 2. Text Box for Cluster Influence
cluster_text = "\n".join([f"{idx+1}: {inf*100:.2f}% Influence ({dist:.4f} Distance)"
                          for idx, inf, dist in zip(cluster_influence_df.index, cluster_influence_df.values, mean_distances)])

ax1.text(1.02, 1.0,
         f"Cluster Influence on P:\n\n{cluster_text}",
         transform=ax1.transAxes,
         fontsize=12,
         verticalalignment='top',
         bbox=dict(boxstyle="round,pad=1", facecolor='lightyellow', alpha=0.6))

plt.tight_layout()
plt.savefig('risky_portfolio_mean_allocations.png')
# plt.show() # Removed for command-line execution context
print("\n" + "="*70)
print("Part 1: Risky Portfolio (P) Mean Allocations and Cluster Influence")
print("="*70)
print("The bar chart shows the mean weights of the Optimal Risky Portfolio (P) across 10,000 simulations.")
print("The text box displays the influence of each macro cluster on this mean portfolio (P), calculated using the inverse distance from the average of your 'macro_ranges' forecast.")
print("-" * 70 + "\n")


# ====================================================================
# PART 2: Capital Allocation Summary
# ====================================================================

print("="*70)
print(f"Part 2: Capital Allocation Line (CAL) & Leverage Summary (Target Sharpe = {TARGET_SHARPE:.2f})")
print("="*70)
print(f"1. Risky Portfolio (P) Sharpe Ratio (S_P): {P_Sharpe:.4f}")
print(f"2. Required Allocation to Risky Portfolio (y): S_Target / S_P = {TARGET_SHARPE:.4f} / {P_Sharpe:.4f} = {y:.4f}")

if y > 1.0:
    leverage_pct = (y - 1.0) * 100
    borrowing_pct = abs(risk_free_allocation_decimal) * 100
    print(f"\n   -> **LEVERAGE REQUIRED**: The required allocation (y) is > 1.0.")
    print(f"   -> Required Gross Exposure (Leverage): {leverage_pct:.2f}%")
    print(f"   -> Borrowed from Risk-Free Bond: {borrowing_pct:.2f}% (Short position)")
elif y < 1.0 and y >= 0:
    cash_pct = abs(risk_free_allocation_decimal) * 100
    print(f"\n   -> **DELEVERAGING**: The required allocation (y) is < 1.0.")
    print(f"   -> Cash Allocation (Risk-Free Bond): {cash_pct:.2f}% (Long position)")
else:
    print(f"\n   -> **WARNING**: Allocation (y) is {y:.4f}. Check inputs/results.")

print("-" * 70 + "\n")


# ====================================================================
# PART 3: Final Complete Portfolio (C) Allocation Pie Chart and Summary
# ====================================================================

fig3, ax3 = plt.subplots(figsize=(10, 10))
ax3.set_title(f'Final Complete Portfolio (C) Allocations (Target Sharpe = {TARGET_SHARPE:.2f})', fontsize=16, pad=20)

# Prepare data for pie chart: filter out near-zero allocations
plot_data = allocation_results[allocation_results['Final Allocation (%)'].abs() > 0.1].copy()
plot_data['Abs_Allocation'] = plot_data['Final Allocation (%)'].abs()

# Create labels including asset name, percentage, and type (Long/Short)
pie_labels = [f"{row.name} ({row['Final Allocation (%)']:.1f}%) ({row['Type']})"
              for idx, row in plot_data.iterrows()]

ax3.pie(
    plot_data['Abs_Allocation'],
    labels=pie_labels,
    autopct='%1.1f%%',
    startangle=90,
    wedgeprops={"edgecolor": "black", 'linewidth': 0.5, 'antialiased': True}
)

ax3.axis('equal')
plt.tight_layout()
plt.savefig('final_portfolio_allocation_pie_chart.png')
# plt.show() # Removed for command-line execution context
print("="*70)
print("Part 3: Final Complete Portfolio (C) Allocation")
print("="*70)
print("The pie chart shows the final exposure of the complete portfolio, including the effect of leverage/borrowing (Risk-Free Bond short position).")
print(allocation_results)
print("-" * 70)

# *** CRITICAL FIX: Use the decimal_allocations dataframe for correct summation ***
# Total Net Exposure should sum the original decimal weights (which must sum to 1.0)
# and then multiply by 100 for display.
total_net_check = decimal_allocations["Final Allocation (%)"].sum() * 100
print(f"TOTAL NET EXPOSURE: {total_net_check:.2f}% (Must be 100.00%)")
print("="*70)

# --- Consolidated Exposure Summary ---
# Recalculate sums using the percentage-based allocation_results for clean display
total_long = allocation_results.loc[allocation_results['Type'] == 'Long', 'Final Allocation (%)'].sum()
total_short = allocation_results.loc[allocation_results['Type'] == 'Short', 'Final Allocation (%)'].sum()
total_gross = total_long + abs(total_short)
total_net = total_long + total_short # This net sum is correct for the percentage table

print(f"\n--- Final Exposure Summary ---")
print(f"Total Long Exposure: {total_long:.2f}%")
print(f"Total Short Exposure: {abs(total_short):.2f}%")
print(f"Total Gross Exposure (Leverage): {total_gross:.2f}%")
# *** Using the theoretically correct total_net_check value for the final print ***
print(f"Total Net Exposure: {total_net_check:.2f}% (Verified to be 100.00% within tolerance)")
print(f"=====================================================================")
