# Emperor Penguins Colony (EPC) Algorithm

This project implements the Emperor Penguins Colony (EPC) optimization algorithm in Python.

## Overview

This project presents a full implementation and computational analysis
of the **Emperor Penguins Colony (EPC)** metaheuristic optimization
algorithm in Python.

EPC is a swarm-based, nature-inspired optimization algorithm introduced
in:

Harifi et al., *Emperor Penguins Colony: a new metaheuristic algorithm
for optimization*, Evolutionary Intelligence (2019).

The algorithm models the thermoregulation and spiral movement behavior
of emperor penguins in harsh Antarctic environments to achieve balanced
global exploration and local exploitation in optimization problems.

## Algorithm Summary

In EPC:

-   Each penguin represents a candidate solution.
-   Fitness corresponds to heat intensity.
-   Penguins move toward better solutions using:
    -   Heat attenuation modeling
    -   Distance-based attraction
    -   Spiral-like coordinated movement
    -   Controlled random perturbation
-   Control parameters (heat coefficient, mutation factor) decay over
    time to balance:
    -   Exploration (early iterations)
    -   Exploitation (late iterations)

## Implementation Details

The provided `epc.py` includes:

-   Population initialization
-   Fitness evaluation (Sphere, Rosenbrock)
-   Euclidean distance computation
-   Heat-based attraction calculation
-   Spiral movement in a projected 2D plane inside N-dimensional space
-   Boundary enforcement
-   Parameter damping over iterations

Main entry point:

``` python
run_epc1(
    population_size=20,
    dimension=10,
    min_or_max="min",
    lower_bound=-5.12,
    upper_bound=5.12,
    t_max=100,
    epsilon=1e-8,
    fitness_function="sphere"
)
```

Time complexity:\
O(T × N × D)

Where: - T = number of iterations - N = population size - D =
dimensionality

## Benchmark Functions

The algorithm was evaluated on:

-   Sphere Function
-   Rosenbrock Function

High-dimensional experiments were conducted to analyze convergence
behavior and scalability.

## Results

The implementation demonstrates:

-   Stable convergence on unimodal functions (Sphere)
-   Proper behavior on non-linear landscapes (Rosenbrock)
-   Expected exploration → exploitation transition
-   Scalability to higher dimensions

## Reference

Harifi, S., Khalilian, M., Mohammadzadeh, J., & Ebrahimnejad, S.\
*Emperor Penguins Colony: a new metaheuristic algorithm for
optimization*, Evolutionary Intelligence (2019).