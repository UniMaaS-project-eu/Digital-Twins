import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import make_interp_spline
import ast
from mpl_toolkits.mplot3d import Axes3D
# plt.rcParams['text.usetex'] = True

# Load Data
csv_path = "multiple_simulation_results_test.csv"
data = pd.read_csv(csv_path)
sns.set_context("talk")
sns.set_style("whitegrid")
colors = sns.color_palette("viridis", len(data["policy_threshold_values"]))

# Seaborn settings for publication-style aesthetics
sns.set_context("talk")  # Larger fonts for readability
sns.set_style("whitegrid")  # Clean background with subtle grid
colors = sns.color_palette("muted")  # Harmonized colors

def plot_maintenance_cost():
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=data, x="policy_threshold_values", y="maintenance_costs",
                 marker="o", linewidth=2.5, color=colors[0])
    plt.xlabel(r'Policy threshold  ($J_{thresh}$)', fontsize=14, fontweight='bold')
    plt.ylabel(r'Maintenance Cost ($C$)', fontsize=14, fontweight='bold')
    plt.yscale('log')
    # plt.title("Impact of Policy Threshold on Maintenance Cost", fontsize=16, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

def plot_maintenance_events():
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=data, x="policy_threshold_values", y="maintenance_events",
                 marker="s", linewidth=2.5, color=colors[1])
    plt.xlabel(r'Policy threshold  ($J_{thresh}$)', fontsize=14, fontweight='bold')
    plt.ylabel("Number of Maintenance Events", fontsize=14, fontweight='bold')
    # plt.title("Impact of Policy Threshold on Maintenance Events", fontsize=16, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

def plot_utilization_rate():
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=data, x="policy_threshold_values", y="utilization_rates",
                 marker="o", linewidth=2.5, color=colors[2])
    plt.xlabel(r'Policy threshold  ($J_{t}$)', fontsize=14, fontweight='bold')
    plt.ylabel(r'Utilization Rate (%)  ($\frac{c_{ij}}{f_{ij}}$)', fontsize=14, fontweight='bold')
    # plt.title("Impact of Policy Threshold on Utilization Rate", fontsize=16, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


def plot_cost_and_utilization():
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # Font and style
    label_fontsize = 28
    tick_fontsize = 22
    title_fontsize = 30
    line_width = 4
    marker_size = 13

    # Left Y-axis: Maintenance Cost (log scale)
    color1 = colors[0]
    line1, = ax1.plot(
        data["policy_threshold_values"],
        data["maintenance_costs"],
        marker="o",
        linewidth=line_width,
        markersize=marker_size,
        color=color1,
        label="Maintenance Cost"
    )
    ax1.set_xlabel(r'Policy threshold  ($J_{thr}$)', fontsize=label_fontsize)
    ax1.set_ylabel(r'Maintenance Cost ($C$)', fontsize=label_fontsize, color=color1)
    ax1.set_yscale('log')
    ax1.tick_params(axis='y', labelcolor=color1, labelsize=tick_fontsize)
    ax1.tick_params(axis='x', labelsize=tick_fontsize)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Right Y-axis: Utilization Rate
    ax2 = ax1.twinx()
    color2 = colors[2]
    line2, = ax2.plot(
        data["policy_threshold_values"],
        data["utilization_rates"],
        marker="D",
        linestyle="--",
        linewidth=line_width,
        markersize=marker_size,
        color=color2,
        label="Utilization Rate"
    )
    ax2.set_ylabel(r'Utilization Rate (%)  ($U$)', fontsize=label_fontsize, color=color2)
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=tick_fontsize)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Combine manually
    ax1.legend(handles=[line1, line2], fontsize=26, loc='lower center')

    plt.tight_layout()
    plt.show()

    threshold_1_idx = data["policy_threshold_values"].index[ data["policy_threshold_values"] == 1 ].tolist()[0]
    threshold_01_idx = data["policy_threshold_values"].index[ data["policy_threshold_values"] == 0.1 ].tolist()[0]
    
    cost_at_1 = data["maintenance_costs"][threshold_1_idx]
    cost_at_01 = data["maintenance_costs"][threshold_01_idx]
    
    # Calculate the reduction percentage
    reduction_percentage = ((cost_at_01 - cost_at_1) / cost_at_01) * 100

    # Add the reduction percentage to the plot as a text annotation
    reduction_text = f"Cost reduction: {reduction_percentage:.2f}% when $J_{{thr}}=1$ compared to $J_{{thr}}=0.1$"
    print(reduction_text)





def plot_mtbm():
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=data, x="policy_threshold_values", y="mtbm_values",
                 marker="o", linewidth=2.5, color=colors[3])
    plt.xlabel(r'Policy threshold  ($J_{thresh}$)', fontsize=14, fontweight='bold')
    plt.ylabel("Mean Time Between Maintenance (days)", fontsize=14, fontweight='bold')
    # plt.title("Impact of Policy Threshold on MTBM", fontsize=16, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

def plot_maintenance_events_and_mtbm():
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # Font and style
    label_fontsize = 28
    tick_fontsize = 22
    title_fontsize = 30
    line_width = 4
    marker_size = 13

    # Left Y-axis: Maintenance Events
    color1 = colors[0]  # same as plot_cost_and_utilization()
    line1, = ax1.plot(
        data["policy_threshold_values"],
        data["maintenance_events"],
        marker="o",             # Circle marker
        linestyle="-",          # Solid line
        linewidth=line_width,
        markersize=marker_size,
        color=color1,
        label="ANME"
    )
    ax1.set_xlabel(r'Policy threshold  ($J_{thr}$)', fontsize=label_fontsize)
    ax1.set_ylabel("Number of Maintenance Events", fontsize=label_fontsize, color=color1)
    ax1.tick_params(axis='y', labelcolor=color1, labelsize=tick_fontsize)
    ax1.tick_params(axis='x', labelsize=tick_fontsize)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Right Y-axis: MTBM
    ax2 = ax1.twinx()
    color2 = colors[2]  # same as plot_cost_and_utilization()
    line2, = ax2.plot(
        data["policy_threshold_values"],
        data["mtbm_values"],
        marker="D",             # Diamond marker
        linestyle="--",         # Dashed line
        linewidth=line_width,
        markersize=marker_size,
        color=color2,
        label="MTBM"
    )
    ax2.set_ylabel("MTBM (days)", fontsize=label_fontsize, color=color2)
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=tick_fontsize)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Combine legends manually to avoid duplicates
    ax1.legend(handles=[line1, line2], fontsize=32, loc='center right')

    ax1.set_ylim(6, 10.5)
    ax2.set_ylim(90, 160)

    plt.tight_layout()
    plt.show()





def plot_grounded_maintenance_aircraft():
    plt.figure(figsize=(12, 6))
    
    for idx, (hangar_capacity, grounded_aircraft, maintenance_aircraft) in enumerate(zip(
            data["hangar_capacity_values"], data["number_of_grounded_aircraft"], data["number_of_maintenance_aircraft"])):
        
        time_steps = np.arange(1, len(grounded_aircraft) + 1)
        plt.plot(time_steps, grounded_aircraft, color=colors[idx], linestyle="-", linewidth=2,
                 label=f'Hangar {hangar_capacity} - Grounded')
        plt.plot(time_steps, maintenance_aircraft, color=colors[idx], linestyle="--", linewidth=2,
                 label=f'Hangar {hangar_capacity} - Maintenance')

    plt.xlabel('Time', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Aircraft', fontsize=14, fontweight='bold')
    # plt.title('Grounded and Maintenance Aircraft Over Time', fontsize=16, fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_density_data():
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    for idx, (policy_threshold, clock_values, counts) in enumerate(data["density_data"]):
        y = np.full_like(clock_values, policy_threshold, dtype=float)
        x = clock_values
        z = np.zeros_like(clock_values)
        dx = np.full_like(clock_values, 0.007, dtype=float)
        dy = 0
        dz = counts  

        ax.bar3d(x, y, z, dx, dy, dz, color=colors[idx], alpha=0.8, edgecolor='black')

    ax.set_xlabel('Percentage of Frequency Spent in Operation', fontsize=14, fontweight='bold')
    ax.set_ylabel('Policy Threshold', fontsize=14, fontweight='bold')
    ax.set_zlabel('Number of Maintenance Events', fontsize=14, fontweight='bold')
    # ax.set_title('Maintenance Event Density Across Policy Thresholds', fontsize=16, fontweight='bold')

    formatter = FuncFormatter(lambda x, _: f'{x * 100:.0f}%')
    ax.xaxis.set_major_formatter(formatter)

    plt.show()

def plot_maintenance_event_distribution():
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    for idx, (policy_threshold, events_number, aircraft_number) in enumerate(zip(
            data["policy_threshold_values"], data["maintenance_event_keys_list"], data["maintenance_event_values_list"])):
        events_number = ast.literal_eval(events_number)
        aircraft_number = ast.literal_eval(aircraft_number)
        x = np.array(list(events_number))
        z = np.array(list(aircraft_number))
        y = np.full_like(x, policy_threshold, dtype=float)

        ax.bar(x, z, zs=policy_threshold, zdir='y', color=colors[idx], alpha=0.8, width=0.6, edgecolor='black')

    ax.set_xlabel('Number of Maintenance Projects', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'Policy threshold  ($J_{thresh}$)', fontsize=14, fontweight='bold')
    ax.set_zlabel('Number of Aircraft', fontsize=14, fontweight='bold')
    # ax.set_title('Maintenance Projects (Events) Distribution Across Policy Thresholds', fontsize=16, fontweight='bold')

    plt.show()

def plot_maintenance_statistics_table():
    means = []
    stds = []
    means1=data["number_of_grounded_days_for_each_policy_per_aircraft"]
    means2=data["number_of_maintenance_days_for_each_policy_per_aircraft"]
    means3=data["mean_project_duration_for_each_policy_per_aircraft"]

    for number_of_maintenance_events in data["number_of_maintenance_events_for_each_policy_for_each_aircraft"]:
        number_of_maintenance_events = ast.literal_eval(number_of_maintenance_events)
        mean_events = np.mean(number_of_maintenance_events)
        std_events = np.std(number_of_maintenance_events)
        means.append(mean_events)
        stds.append(std_events)

    fig, ax = plt.subplots(figsize=(10, len(data["policy_threshold_values"]) * 0.6))
    ax.axis('tight')
    ax.axis('off')

    table_data = [["Policy Threshold", "Mean Maintenance Events per Aircraft", "Mean Grounded Days per Aircraft", "Mean Maintenance Days per Aircraft", "Mean Project Duration"]]
    for i, policy in enumerate(data["policy_threshold_values"]):
        table_data.append([f"{policy}", f"{means[i]:.2f}", f"{means1[i]:.2f}", f"{means2[i]:.2f}", f"{means3[i]:.2f}"])
        # table_data.append([
        # f"{policy}",
        # f"{means[i]:.2f}",
        # f"{float(means1[i]):.2f}",
        # f"{float(means2[i]):.2f}",
        # f"{float(means3[i]):.2f}"
        # ])
        # grounded_days = np.mean(ast.literal_eval(means1[i]))
        # maintenance_days = np.mean(ast.literal_eval(means2[i]))
        # project_duration = np.mean(ast.literal_eval(means3[i]))
        
        # table_data.append([
        #     f"{policy}",
        #     f"{means[i]:.2f}",
        #     f"{grounded_days:.2f}",
        #     f"{maintenance_days:.2f}",
        #     f"{project_duration:.2f}"
        # ])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center')
    table.scale(1.2, 1.3)
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for key, cell in table.get_celld().items():
        cell.set_edgecolor('black')
        if key[0] == 0:
            cell.set_fontsize(11)
            cell.set_text_props(weight='bold')

    # plt.title("Maintenance Events Statistics per Policy", fontsize=16, weight='bold')
    plt.show()

def plot_project_duration_distribution():
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    for idx, (policy_threshold, events_number, aircraft_number) in enumerate(zip(
            data["policy_threshold_values"], data["project_duration_keys_list"], data["project_duration_values_list"])):
        
        events_number = ast.literal_eval(events_number)
        aircraft_number = ast.literal_eval(aircraft_number)
        x = np.array(list(events_number))
        z = np.array(list(aircraft_number))
        y = np.full_like(x, policy_threshold, dtype=float)

        ax.bar(x, z, zs=policy_threshold, zdir='y', color=colors[idx], alpha=0.8, width=0.6, edgecolor='black')

    ax.set_xlabel(r'Maintenance Project Duration (days) ($d_i$)', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'Policy threshold  ($J_{thresh}$)', fontsize=14, fontweight='bold')
    ax.set_zlabel('Number of Maintenance Projects', fontsize=14, fontweight='bold')
    # ax.set_title('Project Duration Distribution Across Policy Thresholds', fontsize=16, fontweight='bold')

    plt.show()

# Run plots
if __name__ == "__main__":
    # # plot_grounded_maintenance_aircraft()
    # # plot_density_data()
    # plot_maintenance_cost()
    # plot_maintenance_events()
    # plot_utilization_rate()
    plot_cost_and_utilization()
    # plot_mtbm()
    
    # plot_maintenance_event_distribution()
    # plot_maintenance_statistics_table()
    # plot_project_duration_distribution()
    plot_maintenance_events_and_mtbm()
