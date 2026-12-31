"""Upwind finite differences for Hamilton-Jacobi-Bellman equations.

The state is dX = (b(X) + Z) dt + s dW and the cost to minimise is

    E [ g(X(T)) + integral_t^T ( q(X) + Z^2 / 2 ) dt ].

The value function V solves

    V_t + min_Z { (b + Z) V_x + Z^2 / 2 } + q + (s^2 / 2) V_xx = 0,  V(T, x) = g(x).

At each time step the scheme is written with a matrix, as in

    V(t - dt) = V(t) + dt * ( A(Z) V(t) + q + Z^2 / 2 ),

where A(Z) takes the difference on the side from which the particle comes.
With this choice, and a small enough time step, the scheme is monotone.

Run:  python hjb_upwind.py
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags


def generator(speed, s, h):
    """Matrix A of the operator speed * d/dx + (s^2/2) d^2/dx^2, upwind in the first term."""
    n = len(speed)
    up = np.maximum(speed, 0) / h
    down = np.maximum(-speed, 0) / h
    diff = np.full(n, s**2 / (2 * h**2))
    up, down = up + diff, down + diff
    main = -(up + down)
    # at the two ends the second derivative is dropped and the difference is one-sided
    A = diags([down[1:], main, up[:-1]], [-1, 0, 1], shape=(n, n), format="lil")
    A[0, 0], A[0, 1] = -speed[0] / h, speed[0] / h
    A[-1, -1], A[-1, -2] = speed[-1] / h, -speed[-1] / h
    return A.tocsr()


def best_control(V, b, h):
    """Control that minimises (b + Z) V_x + Z^2/2, with the upwind difference."""
    d = np.diff(V) / h
    right, left = np.append(d, d[-1]), np.append(d[0], d)
    Zr, Zl = np.maximum(-right, -b), np.minimum(-left, -b)
    cr, cl = (b + Zr) * right + Zr**2 / 2, (b + Zl) * left + Zl**2 / 2
    return np.where(cr <= cl, Zr, Zl)


def solve(b, q, g, s, T, lo, hi, n, z_max, cfl=0.8, keep=False):
    """Value function at time 0 (or at all times with keep=True)."""
    x = np.linspace(lo, hi, n)
    h = x[1] - x[0]
    bx, qx, V = b(x), q(x), g(x)
    rate = (np.abs(bx).max() + z_max) / h + s**2 / h**2
    steps = int(np.ceil(T * rate / cfl))
    dt = T / steps
    table = [V] if keep else None
    for _ in range(steps):
        Z = best_control(V, bx, h)
        V = V + dt * (generator(bx + Z, s, h) @ V + qx + Z**2 / 2)
        if keep:
            table.append(V)
    if keep:
        return x, np.linspace(0, T, steps + 1), np.array(table[::-1])
    return x, V


def linear_quadratic(alpha, q0, g0, s, T):
    """Exact value function for b = alpha x, q = q0 x^2/2, g = g0 x^2/2.

    V(t, x) = P(t) x^2 / 2 + R(t), with the Riccati equation
    -P' = 2 alpha P - P^2 + q0, P(T) = g0, and -R' = s^2 P / 2, R(T) = 0.
    """
    sol = solve_ivp(lambda tau, u: [2 * alpha * u[0] - u[0] ** 2 + q0, s**2 * u[0] / 2],
                    (0, T), [g0, 0.0], rtol=1e-12, atol=1e-13)
    P, R = sol.y[:, -1]
    return lambda x: P * x**2 / 2 + R


def errors(sizes, s, alpha=0.5, q0=1.0, g0=2.0, T=1.0, L=2.0):
    """Largest error on |x| <= 1 for each number of points."""
    exact = linear_quadratic(alpha, q0, g0, s, T)
    out = []
    for n in sizes:
        x, V = solve(lambda x: alpha * x, lambda x: q0 * x**2 / 2, lambda x: g0 * x**2 / 2,
                     s, T, -L, L, n, z_max=2 * g0 * L)
        inside = np.abs(x) <= 1
        out.append(np.abs(V - exact(x))[inside].max())
    return np.array(out)


def double_well(n=401, T=2.0, s=0.0, target=0.0, L=2.0):
    """The example of the notebook: drift x - x^3, final cost |x - target|^2."""
    return solve(lambda x: x - x**3, lambda x: 0 * x, lambda x: (x - target) ** 2,
                 s, T, -L, L, n, z_max=2 * L + 2 * abs(target), keep=True)


def paths(x, times, table, starts, b=lambda x: x - x**3):
    """Optimal paths without noise, from several starting points."""
    grad = np.gradient(table, x, axis=1)
    X = np.empty((len(times), len(starts)))
    X[0] = starts
    for k in range(len(times) - 1):
        dt = times[k + 1] - times[k]
        Z = -np.interp(X[k], x, grad[k])
        X[k + 1] = X[k] + dt * (b(X[k]) + Z)
    return X


if __name__ == "__main__":
    print("Test on a problem with a known solution (linear drift, quadratic cost)")
    for s, sizes in ((0.0, (51, 101, 201, 401, 801)), (0.5, (51, 101, 201, 401))):
        e = errors(sizes, s)
        print(f"\n  noise s = {s}")
        print("  points    largest error    rate")
        for i, (n, err) in enumerate(zip(sizes, e)):
            r = f"{np.log2(e[i - 1] / err):6.2f}" if i else ""
            print(f"  {n:5d}      {err:.3e}     {r}")
    x, times, table = double_well()
    X = paths(x, times, table, np.array([-1.5, -1.0, -0.5, 0.5, 1.0, 1.5]))
    print("\nDouble well, final time 2, target 0")
    print("  start    V(0, start)   final position")
    for a, end in zip(X[0], X[-1]):
        print(f"  {a:5.2f}    {np.interp(a, x, table[0]):.5f}      {end:9.5f}")
