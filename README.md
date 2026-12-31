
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

def choose(w0, w1):
    return int(random.random() < w1 / (w0 + w1))

def alarm(b, e):
    return {(1, 1): 0.95, (1, 0): 0.94,
            (0, 1): 0.29, (0, 0): 0.001}[(b, e)]

b, e, a = 0, 0, 0
count = 0
total = 0

for i in range(21000):
    p = alarm(0, e) if a else 1 - alarm(0, e)
    q = alarm(1, e) if a else 1 - alarm(1, e)
    b = choose(0.999 * p, 0.001 * q)

    p = alarm(b, 0) if a else 1 - alarm(b, 0)
    q = alarm(b, 1) if a else 1 - alarm(b, 1)
    e = choose(0.998 * p, 0.002 * q)

    p = alarm(b, e)
    a = choose((1 - p) * 0.05 * 0.01, p * 0.90 * 0.70)

    if i >= 1000:
        count += b
        total += 1

print("P(Burglary) =", count / total)
```


## Output:
<Show your results>
<img width="723" height="561" alt="image" src="https://github.com/user-attachments/assets/0048851e-9a18-45bd-a0b4-9c040ad0fc44" />

   
<img width="518" height="101" alt="image" src="https://github.com/user-attachments/assets/aae421d7-fc90-4217-8c27-804b9103c52a" />


## Result:
Thus, Gibb's Sampling( Approximate Inference method) is succuessfully implemented using python.
