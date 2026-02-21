"""
EPC implementation
"""

import numpy as np


def rosenbrock(x):
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2)


# evaluate fitness function
def eval_fitness(penguins, fitness_function="sphere"):
    if fitness_function == "sphere":
        return np.sum(penguins**2, axis=1)

    elif fitness_function == "rosenbrock":
        return np.array([rosenbrock(p) for p in penguins], dtype=float)

    else:
        raise ValueError("fitness_function must be 'sphere' or 'rosenbrock'")


# best index
def best_penguin_index(fitness, min_or_max):
    if min_or_max == "min":
        return np.argmin(fitness)

    return np.argmax(fitness)


# calculate euclidean distance
def euclidean_distance(penguins, i, j):
    return np.linalg.norm(penguins[i] - penguins[j])
    # diff = penguins[i] - penguins[j]
    # return np.sqrt(np.sum(diff**2))


# calculate attraction
def calculate_attraction(u, distance):
    return np.exp(-u * distance)


# movement
def movement(penguins, i, j, m, Q_ij, dimension, lb, ub):

    xi = penguins[i]
    xj = penguins[j]
    eps = 1e-12

    # --- Build a 2D plane basis u, v ---
    # u: direction toward target (best). If degenerate: random
    d = xj - xi
    nd = np.linalg.norm(d)
    if nd < eps:
        u = np.random.randn(dimension)
        u /= np.linalg.norm(u) + eps
    else:
        u = d / nd

    # v: random direction orthogonal to u (Gram–Schmidt)
    v = np.random.randn(dimension)
    v -= np.dot(v, u) * u
    nv = np.linalg.norm(v)
    if nv < eps:  # rare fallback
        v = np.random.randn(dimension)
        v -= np.dot(v, u) * u
        nv = np.linalg.norm(v)
    v /= nv + eps

    # Project xi and xj into the plane (2D coordinates)
    ai0 = np.dot(u, xi)  # alpha_i
    bi1 = np.dot(v, xi)  # beta_i
    aj0 = np.dot(u, xj)  # alpha_j
    bj1 = np.dot(v, xj)  # beta_j

    r_i = np.hypot(ai0, bi1)
    r_j = np.hypot(aj0, bj1)

    theta_i = np.arctan2(bi1, ai0)
    theta_j = np.arctan2(bj1, aj0)

    theta_k = (1 - Q_ij) * theta_i + Q_ij * theta_j
    r_k = (1.0 - Q_ij) * r_i + Q_ij * r_j

    ak0 = r_k * np.cos(theta_k)
    ak1 = r_k * np.sin(theta_k)

    plane_i = ai0 * u + bi1 * v
    ortho_i = xi - plane_i

    new_pos = ortho_i + (ak0 * u + ak1 * v)

    new_pos += m * np.random.uniform(-1, 1, dimension)

    return np.clip(new_pos, lb, ub)


def run_epc1(
    population_size,
    dimension,
    min_or_max,
    lower_bound,
    upper_bound,
    t_max,
    epsilon,
    initial_u=0.05,
    initial_m=0.5,
    fitness_function="sphere",
):  # O(T.N.D)
    u = initial_u
    m = initial_m

    # Initialize Population O(N.D)
    penguins = np.random.uniform(lower_bound, upper_bound, (population_size, dimension))

    # Initial fitness and best
    fitness = eval_fitness(penguins, fitness_function)  # O(N.D)
    best_idx = best_penguin_index(fitness, min_or_max)
    best_fit = fitness[best_idx]

    print("EPC")
    print(
        f"Number of Population={population_size} | Dimension={dimension} | Max Iteration={t_max} | epsilon={epsilon} | Initial Fitness={best_fit:.3f}"
    )
    print(
        "=================================================================================="
    )

    for t in range(t_max):  # O(T)

        for i in range(population_size):  # O(N-1)

            if i == best_idx:
                continue

            dist_ij = euclidean_distance(penguins, i=i, j=best_idx)  # O(D)
            Q_ij = calculate_attraction(u, dist_ij)  # O(1)

            penguins[i] = movement(
                penguins, i, best_idx, m, Q_ij, dimension, lower_bound, upper_bound
            )  # O(D)
            if fitness_function == "sphere":
                fitness[i] = np.sum(penguins[i] ** 2)
            else:
                fitness[i] = rosenbrock(penguins[i])

        # identify the best penguin again
        best_idx = best_penguin_index(fitness, min_or_max)  # O(N)
        best_fit = fitness[best_idx]

        # update parameters
        u *= 0.99
        m *= 0.99

        # print progress
        print(
            f"Iter {t+1}/{t_max} | "
            f"best={best_fit:.4f} | "
            f"u={u:2.3f} | "
            f"mutation={m:2.3f}"
        )

        if best_fit <= epsilon:
            break


### --MAIN RUN--

run_epc1(
    population_size=20,
    dimension=10,
    min_or_max="min",
    initial_u=0.05,
    initial_m=0.2,
    lower_bound=-5.12,
    upper_bound=5.12,
    t_max=100,
    epsilon=0.00000001,
    fitness_function="sphere",
)
