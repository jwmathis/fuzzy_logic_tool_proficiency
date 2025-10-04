import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# -------------------------------------
# 1. Define Fuzzy Variables
# -------------------------------------

# Inputs (Antecedents)
# --------------------
# 1. System Load, the minimum power required by components in Watts
# Universe of Discourse: 200W to 800W, covering most gaming/high-end systems
system_load = ctrl.Antecedent(np.arange(200, 801, 1), 'system_load')

# 2. Budget Priority
# Universe of discourse: 0 (Budget is irrelevant) to 10 (Budget is paramount)
budget_priority = ctrl.Antecedent(np.arange(0, 11, 1), 'budget_priority')

# Output (Consequent)
# Recommended PSU margin (The extra wattage the PSU should have above the system load)
# Universe of Discourse: 0% to 50% margin
psu_margin = ctrl.Consequent(np.arange(0, 51, 1), 'psu_margin')


# -------------------------------------------------
# 2. Define Membership Functions (Fuzzy Sets)
# -------------------------------------------------

# System Load (Low, Medium, High)
system_load['low'] = fuzz.trimf(system_load.universe, [200, 200, 350])
system_load['medium'] = fuzz.trimf(system_load.universe, [300, 500, 650])
system_load['high'] = fuzz.trimf(system_load.universe, [600, 800, 800])

# Budget Priority (High_Cost_Savings, Balanced, High_Future_Proof)
budget_priority['high_future_proof'] = fuzz.trimf(budget_priority.universe, [0, 0, 4])
budget_priority['balanced'] = fuzz.trimf(budget_priority.universe, [2, 5, 8])
budget_priority['high_cost_savings'] = fuzz.trimf(budget_priority.universe, [6, 10, 10])

# Recommended PSU Margin (Low, Medium, High)
psu_margin['low'] = fuzz.trimf(psu_margin.universe, [0, 5, 15])
psu_margin['medium'] = fuzz.trimf(psu_margin.universe, [10, 25, 40])
psu_margin['high'] = fuzz.trimf(psu_margin.universe, [35, 45, 50])


# -------------------------------------------------
# 3. Define the Fuzzy Rules (The Knowledge Base)
# -------------------------------------------------

rule1 = ctrl.Rule(system_load['low'] & budget_priority['high_cost_savings'], psu_margin['low'])
rule2 = ctrl.Rule(system_load['low'] & budget_priority['high_future_proof'], psu_margin['medium'])

# Medium load for a medium margin for stability
rule3 = ctrl.Rule(system_load['medium'] & budget_priority['balanced'], psu_margin['medium'])

# High load for stability and efficiency
rule4 = ctrl.Rule(system_load['high'] & budget_priority['high_cost_savings'], psu_margin['medium'])

# Highest load
rule5 = ctrl.Rule(system_load['high'] & budget_priority['high_future_proof'], psu_margin['high'])
rule6 = ctrl.Rule(system_load['medium'] & budget_priority['high_future_proof'], psu_margin['high'])


# -------------------------------------------------
# 4. Create Control System and Simulation
# -------------------------------------------------

psu_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6])
psu_sim = ctrl.ControlSystemSimulation(psu_ctrl)



# -------------------------------------------------
# 5. Run simulation with Test Cases
# -------------------------------------------------

def run_psu_simulation(load, budget_score):
    """
    Runs fuzzy simulation with given crisp values
    :param load:
    :param budget_score:
    :return:
    """
    try:
        psu_sim.input['system_load'] = load
        psu_sim.input['budget_priority'] = budget_score

        # Compute the result
        psu_sim.compute()

        # Extract defuzzified (crisp) output
        recommended_margin_percentage = psu_sim.output['psu_margin']

        # Calculate actual recommended wattage
        recommended_wattage = round(load * (1 + (recommended_margin_percentage / 100)))

        print(f"\n--- FUZZY RECOMMENDER RESULTS ---")
        print(f"System Load (W): {load}W")
        print(f"Budget Priority (0=None, 10=High): {budget_score}")
        print(f"")
        print(f"Recommended Margin (Fuzzy Result): {recommended_margin_percentage:.1f}%")
        print(f"Final Recommended PSU Wattage (W): {recommended_wattage}W")
        print(f"--------------------------------------\n")

    except ValueError as e:
        print(f"Error during simulation: {e}. Check if inputs are within the defined universe.")


# --- TEST CASES ---
# Test Case 1: Budget Gaming PC (Low Load, High budget priority)
print("--- Running Test Case 1: Budget PC Build ---")
run_psu_simulation(load=225, budget_score=9) # 300W load, budget is very high priority(9/10)

# Test Case 2: High-End Workstation (High load, low budget priority / future-proofing
print("--- Running Test Case 2: High-End PC Build ---")
run_psu_simulation(load=750, budget_score=2) # 650W load, budget is low priority(2/10)

# Test Case 3: Balanced Mid-Range Build
print("--- Running Test Case 3: Balanced PC Build ---")
run_psu_simulation(load=500, budget_score=5) # 500W load, budget is balanced(5/10)

# Display the membership functions for visual explanation during presentation)
system_load.view()
budget_priority.view()
psu_margin.view()

plt.show()
