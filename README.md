
# Experiment 03: Implementation of Approximate Inference in Bayesian Networks

**Name:** Logesh N.A  
**Register Number:** 212223240078

## Aim

To implement approximate inference in a Bayesian Network using Gibbs Sampling.

## Algorithm

1. Import the required libraries.
2. Define the Bayesian Network for the alarm problem.
3. Define the probabilities of Burglary, Earthquake and Alarm.
4. Set JohnCalls and MaryCalls as evidence.
5. Initialize the hidden variables.
6. Perform Gibbs Sampling by updating one variable at a time.
7. Repeat the sampling process for a fixed number of iterations.
8. Calculate the approximate probability of Burglary.
9. Display the result and Bayesian Network graph.

## Requirements

```bash
pip install numpy networkx matplotlib
```

## Program

```python
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# 1. Set random seed
np.random.seed(42)

# 2. Define probabilities
P_B = 0.001
P_E = 0.002

# P(Alarm = True) for each combination of B and E
P_A = {
    (0, 0): 0.001,
    (0, 1): 0.29,
    (1, 0): 0.94,
    (1, 1): 0.95
}

# Probability of calls when alarm is ON or OFF
P_J = [0.05, 0.90]
P_M = [0.01, 0.70]

# Evidence: John and Mary both called
john = 1
mary = 1

# 3. Function to select a value
def choose_value(probability):
    return int(np.random.random() < probability)

# 4. Initialize hidden variables
burglary = 0
earthquake = 0
alarm = 1

# 5. Gibbs Sampling
samples = []

total_iterations = 21000
burn_in = 1000

for i in range(total_iterations):

    # Update Burglary
    p1 = P_B * P_A[(1, earthquake)]
    p0 = (1 - P_B) * P_A[(0, earthquake)]

    if alarm == 0:
        p1 = P_B * (1 - P_A[(1, earthquake)])
        p0 = (1 - P_B) * (1 - P_A[(0, earthquake)])

    burglary = choose_value(p1 / (p1 + p0))

    # Update Earthquake
    p1 = P_E * P_A[(burglary, 1)]
    p0 = (1 - P_E) * P_A[(burglary, 0)]

    if alarm == 0:
        p1 = P_E * (1 - P_A[(burglary, 1)])
        p0 = (1 - P_E) * (1 - P_A[(burglary, 0)])

    earthquake = choose_value(p1 / (p1 + p0))

    # Update Alarm using evidence
    p_alarm = P_A[(burglary, earthquake)]

    p1 = p_alarm * P_J[1] * P_M[1]
    p0 = (1 - p_alarm) * P_J[0] * P_M[0]

    alarm = choose_value(p1 / (p1 + p0))

    # Store samples after burn-in
    if i >= burn_in:
        samples.append(burglary)

# 6. Calculate approximate probability
samples = np.array(samples)

probability = np.mean(samples)

print("Total Samples:", len(samples))
print("\nApproximate Probability of Burglary:")
print("P(Burglary = True):", round(probability, 4))
print("P(Burglary = False):", round(1 - probability, 4))

# 7. Draw Bayesian Network
G = nx.DiGraph()

G.add_edges_from([
    ("Burglary", "Alarm"),
    ("Earthquake", "Alarm"),
    ("Alarm", "JohnCalls"),
    ("Alarm", "MaryCalls")
])

pos = {
    "Burglary": (0, 1),
    "Earthquake": (2, 1),
    "Alarm": (1, 0),
    "JohnCalls": (0, -1),
    "MaryCalls": (2, -1)
}

plt.figure(figsize=(8, 5))

nx.draw(
    G,
    pos,
    with_labels=True,
    node_color="lightblue",
    node_size=2500,
    font_weight="bold",
    arrows=True
)

plt.title("Bayesian Network - Alarm Problem")
plt.show()
```


## Output:
<Show your results>
<img width="723" height="561" alt="image" src="https://github.com/user-attachments/assets/0048851e-9a18-45bd-a0b4-9c040ad0fc44" />

   
<img width="518" height="101" alt="image" src="https://github.com/user-attachments/assets/aae421d7-fc90-4217-8c27-804b9103c52a" />


## Result:
Thus, Gibb's Sampling( Approximate Inference method) is succuessfully implemented using python.
