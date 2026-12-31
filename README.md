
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
import random

def joint(b, e, a):
    p = 0.001 if b else 0.999
    p *= 0.002 if e else 0.998
    pa = {(1, 1): 0.95, (1, 0): 0.94, (0, 1): 0.29, (0, 0): 0.001}
    p *= pa[(b, e)] if a else 1 - pa[(b, e)]
    p *= 0.90 if a else 0.05
    p *= 0.70 if a else 0.01
    return p

b, e, a = 0, 0, 0
count = 0
n = 10000

for _ in range(n):
    for v in range(3):
        states = []
        for x in (0, 1):
            values = [b, e, a]
            values[v] = x
            states.append(joint(*values))
        p = states[1] / sum(states)
        new = int(random.random() < p)
        if v == 0:
            b = new
        elif v == 1:
            e = new
        else:
            a = new
    count += a

print("P(Alarm | John, Mary) =", count / n)
```


## Output:
<Show your results>
<img width="723" height="561" alt="image" src="https://github.com/user-attachments/assets/0048851e-9a18-45bd-a0b4-9c040ad0fc44" />

   
<img width="518" height="101" alt="image" src="https://github.com/user-attachments/assets/aae421d7-fc90-4217-8c27-804b9103c52a" />


## Result:
Thus, Gibb's Sampling( Approximate Inference method) is succuessfully implemented using python.
