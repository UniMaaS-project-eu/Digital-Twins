# run_simulations.py
import random
import numpy as np
import pandas as pd
import os
from collections import defaultdict
from build_petri_net import create_aircraft_maintenance_petri_net, AircraftToken, TaskDurationToken, simulate_petri_net_test, simulate_petri_net_with_failures, simulate_petri_net_until_failure_over_reactive, simulate_petri_net_to_test_policy_cost, create_aircraft_maintenance_petri_net_for_adaptations, create_empty_petri_net_for_adaptations, simulate_petri_net_until_failure_semi_reactive
import json
import copy
import matplotlib.pyplot as plt
from snakes.nets import *

class NumpyArrayEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def generate_failure_schedule(time_horizon, num_aircraft, lambda_factor=0.04):
    max_failures_per_day = max(1, num_aircraft // 10)  # Ensure at least 1 failure possible
    failure_schedule = []

    for _ in range(time_horizon):
        is_failure_day = np.random.rand() < (lambda_factor * max_failures_per_day)
        if is_failure_day:
            failures_today = np.random.poisson(lam=3.0)
            failure_schedule.append(min(failures_today, max_failures_per_day))
        else:
            failure_schedule.append(0)
    # failure_schedule = np.random.poisson(lam=lambda_factor * max_failures_per_day, size=time_horizon)
    
    # # Ensure failures do not exceed max allowable per day
    # failure_schedule = np.clip(failure_schedule, 0, max_failures_per_day)
    
    return failure_schedule

 


def configure_and_run_simulation():
    df = pd.read_csv("dataset.csv")
    df['aircraft_id'] = df['aircraft_id'].astype(int)
    df['task_id'] = df['task_id'].astype(int)
    aircraft_ids = df['aircraft_id'].unique().tolist()
    task_ids = df['task_id'].unique().tolist()
    random.seed(5)
    num_aircraft = len(aircraft_ids)
    num_tasks = len(task_ids)
    print(f'the number of aircrafts is {num_aircraft}')
    print(f'the number of tasks is {num_tasks}')
    steps = 1000
    frequencies = {int(aircraft): {} for aircraft in aircraft_ids}
    durations = {int(aircraft): {} for aircraft in aircraft_ids}
    thresholds = {int(aircraft): {} for aircraft in aircraft_ids}

    for _, row in df.iterrows():
        aircraft = int(row['aircraft_id'])
        task = int(row['task_id'])
        frequency = int(row['frequency_days'])
        duration = float(row['workdays'])

        frequencies[aircraft][task] = frequency
        durations[aircraft][task] = duration
        thresholds[aircraft][task] = round(random.uniform(0.6, 0.9), 1)
    # policy_threshold_values = np.linspace(0.1,1,10)
    policy_threshold_values = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
    # policy_threshold_values = [0.1,0.3,0.6,0.9]
    hangar_capacity_values = [3]

    task_to_aircraft = {int(task): [] for task in task_ids}
    for aircraft in aircraft_ids:
        for task in durations[aircraft]:
            task_to_aircraft[task].append(aircraft)
    # print("thresholds",thresholds)
    failure_schedule=generate_failure_schedule(steps,num_aircraft,lambda_factor=0.05)
    

    run_simulation(num_tasks, task_ids, num_aircraft, steps, frequencies, durations, thresholds, policy_threshold_values, hangar_capacity_values, df, task_to_aircraft) 

def configure_and_run_simulation_with_adaptations():
    df = pd.read_csv("dataset.csv")
    df['aircraft_id'] = df['aircraft_id'].astype(int)
    df['task_id'] = df['task_id'].astype(int)
    aircraft_ids = df['aircraft_id'].unique().tolist()
    task_ids = df['task_id'].unique().tolist()
    random.seed(5)
    num_aircraft = len(aircraft_ids)
    num_tasks = len(task_ids)
    print(f'the number of aircrafts is {num_aircraft}')
    print(f'the number of tasks is {num_tasks}')
    steps = 300
    # steps=20
    frequencies = {int(aircraft): {} for aircraft in aircraft_ids}
    durations = {int(aircraft): {} for aircraft in aircraft_ids}
    thresholds = {int(aircraft): {} for aircraft in aircraft_ids}

    for _, row in df.iterrows():
        aircraft = int(row['aircraft_id'])
        task = int(row['task_id'])
        frequency = int(row['frequency_days'])
        duration = float(row['workdays'])

        frequencies[aircraft][task] = frequency
        durations[aircraft][task] = duration
        thresholds[aircraft][task] = round(random.uniform(0.6, 0.9), 1)
    # policy_threshold_values = np.linspace(0.1,1,10)
    policy_threshold_values = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
    # policy_threshold_values=[0.2,0.4]
    hangar_capacity_values = [4]
    # print("thresholds",thresholds)
    failure_schedule=generate_failure_schedule(steps,num_aircraft,lambda_factor=0.04)

    task_to_aircraft = {int(task): [] for task in task_ids}
    for aircraft in aircraft_ids:
        for task in durations[aircraft]:
            task_to_aircraft[task].append(aircraft)
    
    

    run_simulation_with_adaptations(num_tasks, task_ids, num_aircraft, steps, frequencies, durations, thresholds, policy_threshold_values, hangar_capacity_values, failure_schedule, df, task_to_aircraft)


def run_simulation(num_tasks, tasks, num_aircraft, steps, frequencies, durations, thresholds, policy_threshold_values, hangar_capacity_values, df, task_to_aircraft):
    utilization_rates = []
    maintenance_costs = []
    maintenance_events = []
    mtbm_values = []
    density_data = []
    grounded_aircraft_data=[]
    maintenance_event_distributions_list = []
    project_duration_distributions_list = []
    number_of_maintenance_events_for_each_policy_for_each_aircraft = []
    number_of_grounded_days_for_each_policy_per_aircraft = []
    number_of_maintenance_days_for_each_policy_per_aircraft = []
    mean_project_duration_for_each_policy_per_aircraft = []
    utilization_rate_data = []
    maintenance_event_keys_list = []
    maintenance_event_values_list = []
    project_duration_values_list = []
    project_duration_keys_list = []
    utilization_clock_when_maintenance_event = defaultdict(list)

    for hangar_capacity in hangar_capacity_values:
        for policy_threshold in policy_threshold_values:
            utilization_clock_when_maintenance_event = defaultdict(list)
            aggregated_counts = defaultdict(list)
            aircraft_tokens = []
            for aircraft_id, group in df.groupby('aircraft_id'):
                clocks_dict = {
                    int(row['task_id']): int(row['clocks'])  # Cast task and clock to int if needed
                    for _, row in group.iterrows()
                }
                token = AircraftToken(id=aircraft_id, clocks_dict=clocks_dict)
                aircraft_tokens.append(token)
            net = create_aircraft_maintenance_petri_net(tasks, num_aircraft, frequencies, thresholds, durations, policy_threshold, utilization_clock_when_maintenance_event, aircraft_tokens, task_to_aircraft)
            cost, number_of_maintenance_events_for_each_aircraft, aircraft_data, mean_mtbm, number_of_grounded_aircraft, number_of_maintenance_aircraft, hangar_availability_list, maintenance_event_distribution, project_duration_distribution, number_of_grounded_days_for_each_aircraft, number_of_maintenance_days_for_each_aircraft, mean_project_duration_for_each_aircraft = simulate_petri_net_test(net, tasks, num_aircraft, steps, hangar_capacity, frequencies, thresholds, utilization_clock_when_maintenance_event, durations)                   
            # print(aircraft_data.values())
            avg_utilization = np.mean([data["Utilization Rate"] for data in aircraft_data.values()])
            maintenance_costs.append(cost)
            number_of_maintenance_events_for_each_policy_for_each_aircraft.append(number_of_maintenance_events_for_each_aircraft)
            maintenance_event_distributions_list.append(maintenance_event_distribution)
            project_duration_distributions_list.append(project_duration_distribution)
            maintenance_events.append(np.mean(number_of_maintenance_events_for_each_aircraft))
            utilization_rates.append(avg_utilization)
            mtbm_values.append(mean_mtbm)
            number_of_grounded_days_for_each_policy_per_aircraft.append(np.mean(number_of_grounded_days_for_each_aircraft))
            number_of_maintenance_days_for_each_policy_per_aircraft.append(np.mean(number_of_maintenance_days_for_each_aircraft))
            mean_project_duration_for_each_policy_per_aircraft.append(np.mean(mean_project_duration_for_each_aircraft))
            for aircraft_id, values in utilization_clock_when_maintenance_event.items():
                clock_values, counts = np.unique(values, return_counts=True)
                for value, count in zip(clock_values, counts):
                    aggregated_counts[value].append(count)
            averaged_counts = {value: round(np.mean(counts),2) for value, counts in aggregated_counts.items()}
            clock_values = np.array(sorted(averaged_counts.keys()))
            counts = np.array([averaged_counts[val] for val in clock_values])
            density_data.append((policy_threshold, clock_values, counts))
            utilization_rate_data.append((policy_threshold, hangar_capacity, avg_utilization))
            if policy_threshold==1:
                grounded_aircraft_data.append((hangar_capacity, number_of_grounded_aircraft, hangar_availability_list))
    
    for distribution in maintenance_event_distributions_list:
        maintenance_event_keys_list.append(list(distribution.keys()))
        maintenance_event_values_list.append(list(distribution.values()))

    for distribution in project_duration_distributions_list:
        project_duration_keys_list.append(list(distribution.keys()))
        project_duration_values_list.append(list(distribution.values()))

    print(number_of_maintenance_events_for_each_policy_for_each_aircraft)

    export_data = {
    'policy_threshold_values': policy_threshold_values,
    'maintenance_costs': maintenance_costs,
    'maintenance_events': maintenance_events,
    'utilization_rates': utilization_rates,
    'mtbm_values': mtbm_values,
    'density_data': density_data,
    'maintenance_event_keys_list': maintenance_event_keys_list,
    'maintenance_event_values_list': maintenance_event_values_list,
    'project_duration_values_list': project_duration_values_list,
    'project_duration_keys_list': project_duration_keys_list,
    'number_of_maintenance_events_for_each_policy_for_each_aircraft': number_of_maintenance_events_for_each_policy_for_each_aircraft,
    'number_of_grounded_days_for_each_policy_per_aircraft': number_of_grounded_days_for_each_policy_per_aircraft,
    'number_of_maintenance_days_for_each_policy_per_aircraft': number_of_maintenance_days_for_each_policy_per_aircraft,
    'mean_project_duration_for_each_policy_per_aircraft': mean_project_duration_for_each_policy_per_aircraft
    # 'number_of_grounded_aircraft': number_of_grounded_aircraft,
    # 'number_of_maintenance_aircraft': number_of_maintenance_aircraft,
    # 'hangar_capacity_values':hangar_capacity_values
    }
    export_df = pd.DataFrame(export_data)

    # # Export to CSV
    export_df.to_csv("simulation_results_dataset_horizon1000_hangar3.csv", index=False)

    print("CSV exported successfully as 'simulation_results.csv'")


def run_simulation_with_adaptations(num_tasks, tasks, num_aircraft, steps, frequencies, durations, thresholds, policy_threshold_values, hangar_capacity_values, failure_schedule, df, task_to_aircraft):
    # utilization_rates = []
    # maintenance_costs = []
    # maintenance_events = []
    # mtbm_values = []
    # density_data = []
    # grounded_aircraft_data=[]
    # maintenance_event_distributions_list = []
    # project_duration_distributions_list = []
    # number_of_maintenance_events_for_each_policy_for_each_aircraft = []
    # utilization_rate_data = []
    # maintenance_event_keys_list = []
    # maintenance_event_values_list = []
    # project_duration_values_list = []
    # project_duration_keys_list = []
    # utilization_clock_when_maintenance_event = defaultdict(list)
    best_initial_policy=None
    utilization_clock_when_maintenance_event = defaultdict(list)
    best_cost = float('inf')
    for policy in policy_threshold_values:
            # print(type(saved_net_at_failure))
            # test_net = copy.deepcopy(saved_net_at_failure)
            aircraft_tokens = []
            for aircraft_id, group in df.groupby('aircraft_id'):
                clocks_dict = {
                    int(row['task_id']): int(row['clocks'])  # Cast task and clock to int if needed
                    for _, row in group.iterrows()
                }
                token = AircraftToken(id=aircraft_id, clocks_dict=clocks_dict)
                aircraft_tokens.append(token)
            test_net = create_aircraft_maintenance_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, aircraft_tokens, task_to_aircraft)
            #RUN IT FOR THE REST OF THE TIME HORIZON TO FIND THE POLICY COST (meaning from failure_time unil end of steps variable) 
            # print(type(test_net))
            cost= simulate_petri_net_to_test_policy_cost(test_net, tasks, num_aircraft, steps,4, frequencies, thresholds,utilization_clock_when_maintenance_event, durations, policy)
            if cost < best_cost:
                best_cost = cost
                best_initial_policy = policy

    aircraft_tokens = []
    for aircraft_id, group in df.groupby('aircraft_id'):
        clocks_dict = {
            int(row['task_id']): int(row['clocks'])  # Cast task and clock to int if needed
            for _, row in group.iterrows()
        }
        token = AircraftToken(id=aircraft_id, clocks_dict=clocks_dict)
        aircraft_tokens.append(token)
    print(failure_schedule)
    net = create_aircraft_maintenance_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, aircraft_tokens, task_to_aircraft)
    # cumulative_cost_over_time_no_adaptations, grounded_aircraft_static, maintenance_aircraft_static = simulate_petri_net_with_failures(net, tasks, num_aircraft, steps, 3, frequencies, thresholds, utilization_clock_when_maintenance_event, durations, failure_schedule, best_initial_policy)
    cumulative_cost_over_time_no_adaptations = simulate_petri_net_with_failures(net, tasks, num_aircraft, steps, 4, frequencies, thresholds, utilization_clock_when_maintenance_event, durations, failure_schedule, best_initial_policy)
    selected_policies_static = [(0, best_initial_policy)]

    aircraft_tokens = []
    for aircraft_id, group in df.groupby('aircraft_id'):
        clocks_dict = {
            int(row['task_id']): int(row['clocks'])  # Cast task and clock to int if needed
            for _, row in group.iterrows()
        }
        token = AircraftToken(id=aircraft_id, clocks_dict=clocks_dict)
        aircraft_tokens.append(token)
    utilization_clock_when_maintenance_event = defaultdict(list)
    print(failure_schedule)
    net = create_aircraft_maintenance_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, aircraft_tokens, task_to_aircraft)
    # print(net.get_marking())
    initial_net = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
    initial_net.set_marking(net.get_marking())
    # print(initial_net.get_marking())
    cumulative_cost_over_time_over_reactive = []
    grounded_aircraf_over_time_over_reactive=[]
    maintenance_aircraf_over_time_over_reactive=[]
    selected_policies_over_reactive = [(0,0.7)]
    step = 0
    total_cost=0
    best_policy=best_initial_policy
    while step<steps:
        failure_time, net_at_failure, cumulative_cost= simulate_petri_net_until_failure_over_reactive(net, tasks, num_aircraft, steps-step, 4, frequencies, thresholds, utilization_clock_when_maintenance_event, durations, failure_schedule[step:], best_policy, total_cost)
        saved_net_at_failure = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
        saved_net_at_failure.set_marking(net_at_failure.get_marking())  
        cumulative_cost_over_time_over_reactive.extend(cumulative_cost)  
        # grounded_aircraf_over_time_over_reactive.extend(grounded_aircraft_over_reactive)
        # maintenance_aircraf_over_time_over_reactive.extend(maintenance_aircraft_over_reactive)
        total_cost = cumulative_cost[-1] if cumulative_cost else total_cost                                                                      
        #RUN simulate_petri_net_to_test_policy_cost FROM failure_time until end of steps and select best policy
        # best_policy = None
        best_cost = float('inf')
        for policy in policy_threshold_values:
            # print(type(saved_net_at_failure))
            # test_net = copy.deepcopy(saved_net_at_failure)
            test_net = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
            test_net.set_marking(saved_net_at_failure.get_marking())
            #RUN IT FOR THE REST OF THE TIME HORIZON TO FIND THE POLICY COST (meaning from failure_time unil end of steps variable) 
            # print(type(test_net))
            cost= simulate_petri_net_to_test_policy_cost(test_net, tasks, num_aircraft, steps-(step + failure_time), 4, frequencies, thresholds,utilization_clock_when_maintenance_event, durations, policy)
            if cost <= best_cost:
                best_cost = cost
                best_policy = policy 
        print(f"selected policy {best_policy}")
        selected_policies_over_reactive.append((step + failure_time, best_policy)) 
        step += failure_time+1
        if step < steps:
            # net = copy.deepcopy(saved_net_at_failure)
            net = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
            net.set_marking(saved_net_at_failure.get_marking())
    print(f"Length of the cumulative cost {len(cumulative_cost_over_time_over_reactive)}")




    aircraft_tokens = []
    for aircraft_id, group in df.groupby('aircraft_id'):
        clocks_dict = {
            int(row['task_id']): int(row['clocks'])  # Cast task and clock to int if needed
            for _, row in group.iterrows()
        }
        token = AircraftToken(id=aircraft_id, clocks_dict=clocks_dict)
        aircraft_tokens.append(token)
    print(failure_schedule)
    utilization_clock_when_maintenance_event = defaultdict(list)
    net = create_aircraft_maintenance_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, aircraft_tokens, task_to_aircraft)
    # print(net.get_marking())
    initial_net = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
    initial_net.set_marking(net.get_marking())
    # print(initial_net.get_marking())
    cumulative_cost_over_time_semi_reactive = []
    grounded_aircraft_over_time_semi_reactive=[]
    maintenance_aircraft_over_time_semi_reactive=[]
    selected_policies_semi_reactive = [(0,0.7)]
    step = 0
    total_cost=0
    best_policy=best_initial_policy
    while step<steps:
        failure_time, net_at_failure, cumulative_cost = simulate_petri_net_until_failure_semi_reactive(net, tasks, num_aircraft, steps-step, 4, frequencies, thresholds, utilization_clock_when_maintenance_event, durations, failure_schedule[step:], best_policy, total_cost)
        saved_net_at_failure = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
        saved_net_at_failure.set_marking(net_at_failure.get_marking())  
        cumulative_cost_over_time_semi_reactive.extend(cumulative_cost)  
        # grounded_aircraft_over_time_semi_reactive.extend(grounded_aircraft_semi_reactive)
        # maintenance_aircraft_over_time_semi_reactive.extend(maintenance_aircraft_semi_reactive)
        total_cost = cumulative_cost[-1] if cumulative_cost else total_cost                                                                      
        #RUN simulate_petri_net_to_test_policy_cost FROM failure_time until end of steps and select best policy
        # best_policy = None
        best_cost = float('inf')
        for policy in policy_threshold_values:
            # print(type(saved_net_at_failure))
            # test_net = copy.deepcopy(saved_net_at_failure)
            test_net = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
            test_net.set_marking(saved_net_at_failure.get_marking())
            #RUN IT FOR THE REST OF THE TIME HORIZON TO FIND THE POLICY COST (meaning from failure_time unil end of steps variable) 
            # print(type(test_net))
            cost= simulate_petri_net_to_test_policy_cost(test_net, tasks, num_aircraft, steps-(step + failure_time), 4, frequencies, thresholds,utilization_clock_when_maintenance_event, durations, policy)
            if cost < best_cost:
                best_cost = cost
                best_policy = policy 
        print(f"selected policy {best_policy}")
        selected_policies_semi_reactive.append((step + failure_time, best_policy)) 
        step += failure_time+1
        if step < steps:
            # net = copy.deepcopy(saved_net_at_failure)
            net = create_empty_petri_net_for_adaptations(tasks, num_aircraft, frequencies, thresholds, durations, utilization_clock_when_maintenance_event, task_to_aircraft)
            net.set_marking(saved_net_at_failure.get_marking())
    print(f"Length of the cumulative cost {len(cumulative_cost_over_time_semi_reactive)}")



    results_dir = "adaptive_results_hangar4_moreFailures_final_hopefully2"
    os.makedirs(results_dir, exist_ok=True)

    # Save cumulative costs
    pd.DataFrame({
        "Time": list(range(1, len(cumulative_cost_over_time_over_reactive))),
        "Cost": cumulative_cost_over_time_over_reactive[1:]
    }).to_csv(f"{results_dir}/cumulative_cost_over_reactive.csv", index=False)

    pd.DataFrame({
        "Time": list(range(1, len(cumulative_cost_over_time_semi_reactive))),
        "Cost": cumulative_cost_over_time_semi_reactive[1:]
    }).to_csv(f"{results_dir}/cumulative_cost_semi_reactive.csv", index=False)

    pd.DataFrame({
        "Time": list(range(len(cumulative_cost_over_time_no_adaptations))),
        "Cost": cumulative_cost_over_time_no_adaptations
    }).to_csv(f"{results_dir}/cumulative_cost_static.csv", index=False)
    pd.DataFrame({
        "Time": list(range(len(failure_schedule))),
        "Failures": failure_schedule
    }).to_csv(f"{results_dir}/failures.csv", index=False)

    # Save policy selections
    pd.DataFrame(selected_policies_over_reactive, columns=["Time", "Policy"]).to_csv(f"{results_dir}/policies_over_reactive.csv", index=False)
    pd.DataFrame(selected_policies_semi_reactive, columns=["Time", "Policy"]).to_csv(f"{results_dir}/policies_semi_reactive.csv", index=False)
    pd.DataFrame(selected_policies_static, columns=["Time", "Policy"]).to_csv(f"{results_dir}/policies_static.csv", index=False)

    print("Simulation results saved to CSV.")


def plot_simulation_results(results_dir="adaptive_results_hangar4_moreFailures_final_hopefully2"):
    

    df_or = pd.read_csv(f"{results_dir}/cumulative_cost_over_reactive.csv")
    df_sr = pd.read_csv(f"{results_dir}/cumulative_cost_semi_reactive.csv")
    df_static = pd.read_csv(f"{results_dir}/cumulative_cost_static.csv")

    # Read policy changes
    df_pol_or = pd.read_csv(f"{results_dir}/policies_over_reactive.csv")
    df_pol_sr = pd.read_csv(f"{results_dir}/policies_semi_reactive.csv")
    df_pol_static = pd.read_csv(f"{results_dir}/policies_static.csv")

    # Convert for plotting
    cumulative_cost_over_time_over_reactive = df_or["Cost"].tolist()
    cumulative_cost_over_time_semi_reactive = df_sr["Cost"].tolist()
    cumulative_cost_over_time_no_adaptations = df_static["Cost"].tolist()

    times_or, policies_or = df_pol_or["Time"].tolist(), df_pol_or["Policy"].tolist()
    times_sr, policies_sr = df_pol_sr["Time"].tolist(), df_pol_sr["Policy"].tolist()
    static_policy_time = list(range(len(cumulative_cost_over_time_no_adaptations)))
    static_policy_val = [df_pol_static["Policy"].iloc[0]] * len(static_policy_time)

    fig, ax1 = plt.subplots(figsize=(14, 7))
    title_fontsize = 28
    label_fontsize = 30
    tick_fontsize1 = 20
    tick_fontsize2 = 18
    legend_fontsize = 20
    line_width1=4
    line_width2=1

    ax1.plot(df_or["Time"], df_or["Cost"], label='Cumulative Cost Over-Reactive', color='blue', zorder=3, linewidth=line_width1)
    ax1.plot(df_sr["Time"], df_sr["Cost"], label='Cumulative Cost Semi-Reactive', color='orange', zorder=3, linewidth=line_width1)
    ax1.plot(df_static["Time"], df_static["Cost"], label='Cumulative Cost Static', color='grey', zorder=3, linewidth=line_width1)

    # ax1.set_yscale('log')

    ax1.set_xlabel('Time Steps (days)', fontsize=label_fontsize)
    ax1.set_ylabel(r'Cumulative Cost ($C$)', fontsize=label_fontsize)
    # ax1.set_title('Cumulative Cost with Adaptive Policies', fontsize=title_fontsize)
    # ax1.grid()
    ax1.grid(zorder=0, linestyle="--", alpha=0.6)

    # ax2 = ax1.twinx()
    # ax2.set_ylabel('Policy Threshold', fontsize=label_fontsize)
    # ax2.set_yticks([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
    # ax2.set_ylim(0, 3.7)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Number of Unscheduled Events', fontsize=label_fontsize, color='green')
    ax2.set_ylim(0,18)  # Keep this low so it doesn't dominate the view
    ax2.set_yticks([0,2,4,6])  # Hide y-axis ticks
    ax2.tick_params(axis='y', colors='green')

    # failure_times = df_pol_or["Time"].tolist()

    # # Plot failure events as Dirac-like spikes
    # for ft in failure_times:
    #     ax2.plot([ft, ft], [0, 1], color='green', linestyle='--', linewidth=1.2, alpha=0.7, zorder=0)

    df_failures = pd.read_csv(f"{results_dir}/failures.csv")
    failure_times = df_failures["Time"].tolist()
    failure_counts = df_failures["Failures"].tolist()

    # Plot actual number of failures
    ax2.plot(failure_times, failure_counts, color='green', linestyle='--',
            label='Number of Failures', linewidth=line_width2, zorder=1)

    # Right Y-axis for policy values
    # ax2 = ax1.twinx()
    # ax2.set_ylabel('Policy Threshold')
    # times_or, policies_or = zip(*selected_policies_over_reactive)
    # times_sr, policies_sr = zip(*selected_policies_semi_reactive)

    min_cost = min(min(cumulative_cost_over_time_over_reactive),
                   min(cumulative_cost_over_time_semi_reactive),
                   min(cumulative_cost_over_time_no_adaptations))
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    legend=ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=legend_fontsize)
    # legend1 = ax1.legend(lines1, labels1, loc='upper left', fontsize=legend_fontsize, title_fontsize=legend_fontsize)
    # legend2 = ax2.legend(lines2, labels2, loc='upper right', fontsize=legend_fontsize, title_fontsize=legend_fontsize)
    ax1.add_artist(legend)
    ax1.tick_params(axis='both', labelsize=tick_fontsize1)
    ax2.tick_params(axis='y', labelsize=tick_fontsize2)

    plt.tight_layout()
    plt.show()


def calculate_cost_reduction():
    static_df = pd.read_csv("adaptive_results_hangar4_moreFailures_final_hopefully2/cumulative_cost_static.csv")
    semi_reactive_df = pd.read_csv("adaptive_results_hangar4_moreFailures_final_hopefully2/cumulative_cost_semi_reactive.csv")
    over_reactive_df = pd.read_csv("adaptive_results_hangar4_moreFailures_final_hopefully2/cumulative_cost_over_reactive.csv")

    # Get final cumulative cost from each strategy
    final_cost_static = static_df["Cost"].iloc[-1]
    final_cost_semi_reactive = semi_reactive_df["Cost"].iloc[-1]
    final_cost_over_reactive = over_reactive_df["Cost"].iloc[-1]

    # Compute % reduction
    reduction_percentage_static = ((final_cost_static - final_cost_semi_reactive) / final_cost_static) * 100
    reduction_percentage_over_reactive = ((final_cost_over_reactive - final_cost_semi_reactive) / final_cost_over_reactive) * 100

    print(f"Percentage reduction in cost (Semi-Reactive vs Static): {reduction_percentage_static:.2f}%")
    print(f"Percentage reduction in cost (Semi-Reactive vs Over-Reactive): {reduction_percentage_over_reactive:.2f}%")


configure_and_run_simulation_with_adaptations()
plot_simulation_results()
calculate_cost_reduction()
