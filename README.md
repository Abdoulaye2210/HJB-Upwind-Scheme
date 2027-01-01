# An upwind scheme for Hamilton-Jacobi-Bellman equations

A finite difference method for problems of stochastic control in one dimension, written with matrices, and tested against a problem whose exact solution is known.

## The problem

The state follows $`dX=(b(X)+Z)\,dt+s\,dW`$, where $Z$ is the control. The value function is the least expected cost

```math
V(t,x)=\min_Z\;\mathbb E\left[\,g(X_T)+\int_t^T\Big(q(X_u)+\tfrac12 Z_u^2\Big)du\;\Big|\;X_t=x\right],
```

and it solves

```math
\partial_t V+\min_Z\left\{(b+Z)\,\partial_x V+\tfrac12 Z^2\right\}+q+\tfrac{s^2}{2}\,\partial_{xx}V=0,
\qquad V(T,x)=g(x).
```

## The scheme

Going back in time, one step is

```math
V^{n}=V^{n+1}+\Delta t\left(A(Z)\,V^{n+1}+q+\tfrac12 Z^2\right).
```

The matrix $A(Z)$ is tridiagonal. The derivative in $x$ is replaced by a difference on the side from which the state comes: to the right where $b+Z>0$, to the left where $b+Z<0$. At each point the program computes the best control for each of the two sides and keeps the cheaper one.

With this choice the coefficients outside the diagonal are never negative inside the interval. At its two ends the difference is taken toward the inside. If the time step satisfies

```math
\Delta t\left(\frac{\max|b+Z|}{h}+\frac{s^2}{h^2}\right)\le 1,
```

the scheme is monotone: a larger cost at one time gives a larger cost at all earlier times. Monotone, stable and consistent schemes converge to the value function [1, 2]. A centered difference does not have this property and may oscillate.

## Test with an exact solution

For a linear drift $b(x)=\alpha x$ and quadratic costs, $V(t,x)=\tfrac12P(t)x^2+R(t)$, where $P$ solves a Riccati equation. The table gives the largest error at time 0 for $|x|\le1$, with $\alpha=1/2$, $q=x^2/2$, $g=x^2$ and $T=1$.

| Points | Error without noise | Order | Error with noise $s=0.5$ | Order |
|---:|---:|---:|---:|---:|
| 51 | 4.66e-02 | | 4.83e-02 | |
| 101 | 2.45e-02 | 0.93 | 2.52e-02 | 0.94 |
| 201 | 1.23e-02 | 0.99 | 1.27e-02 | 0.99 |
| 401 | 6.16e-03 | 1.00 | 6.36e-03 | 1.00 |
| 801 | 3.08e-03 | 1.00 | | |

<p align="center"><img src="figure.png" width="720" alt="Order of convergence, and optimal paths in the double well"></p>

(a) The errors of the table on logarithmic scales, with the fitted line and a triangle of slope 1. (b) A second example, the double well $b(x)=x-x^3$ with final cost $x^2$ and $T=2$. Without control the paths go to $-1$ and $1$. The optimal paths leave these two points and come closer to $0$.

## Files

| File | Contents |
|:---|:---|
| `hjb_upwind.py` | the scheme, the exact solution, the test and the double well |
| `figure.py` | draws `figure.png` |
| `plotstyle.py` | the look of the figure |
| `upwind finite difference scheme.ipynb` | first version of the scheme in matrix form |

## How to run

```
pip install numpy scipy matplotlib
python hjb_upwind.py
python figure.py
```

To solve another problem, give the functions `b`, `q` and `g` to `solve` in `hjb_upwind.py`.

## References

1. M. G. Crandall and P.-L. Lions, *Two approximations of solutions of Hamilton-Jacobi equations*, Mathematics of Computation 43 (1984), 1-19.
2. G. Barles and P. E. Souganidis, *Convergence of approximation schemes for fully nonlinear second order equations*, Asymptotic Analysis 4 (1991), 271-283.

## See also

[Double-Well-Optimal-Control](https://github.com/Abdoulaye2210/Double-Well-Optimal-Control): the passage from one well to the other, solved also with Pontryagin's principle.

## License

© 2026 Abdoulaye Thiam. The programs, the data, the tables and the figures of this repository are under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), see the file `LICENSE`. Everybody may use, change and share them, on the condition that the author is named.

## Author

Abdoulaye Thiam, Department of Mathematics, Allen University, Columbia, South Carolina, USA. [ORCID 0009-0009-0731-0718](https://orcid.org/0009-0009-0731-0718)
