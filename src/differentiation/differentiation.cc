/**
 * # Numerical Differentiation
 *
 * Numerical Differentiation is a method where we perform the derivative of a function over a given interval.
 * It measures the rate of change of a given function.
 *
 * If a step size is not given, we calculate the optimal step size for the given rate
 *
 * The three methods for calculating the derivative of a function numerically include the following, with varying measures of accuracy
 * - Forward Difference
 * - Backward Difference
 * - Central Difference
 *
 * The method to choose depends 
 *
 * TODO: Include m'th point method for n'th derivative function
 * TODO: Include 3 point method for FD, CD and BD differentiation
 * TODO: Include derivative calculations for varying step sizes
 *
 * ## References
 * - https://fncbook.github.io/v1.0/localapprox/fd-converge.html
 */
#include <cmath>
#include <cfloat>
#include "differentiation.h"

/// Find an optimal step size to use
inline double optimal_step(double x) {
    auto h = sqrt(DBL_EPSILON) * (x == 0 ? DBL_EPSILON : x);
    return h > 0 ? h : -h;
}

/// Find an optimal step size to use at a given degree, useful for higher-order differentiation
inline double optimal_step(double x, int n) {
    if (n > 1) {
        auto h = (x == 0 ? DBL_EPSILON : x) * std::pow(DBL_EPSILON, 1.0/(n+1));
        return h > 0 ? h : -h;
    } else {
        return optimal_step(x);
    }
}

/**
 * Computes the forward difference derivative of the given function given an arbitrary step size
 */
template<typename F>
double differentiate_fd(F&& fun, double v, double h) {
    // perform forward difference
    return (fun(v+h) - fun(v))/h;
}

/**
 * Computes the forward difference derivative of the given function
 */
template<typename F>
double differentiate_fd(F&& fun, double v) {
    return differentiate_fd(fun, v, optimal_step(v));
}

/**
 * Computes the backward difference derivative of the given function given an arbitrary step size
 */
template<typename F>
double differentiate_bd(F&& fun, double v, double h) {
    // perform forward difference
    return (fun(v) - fun(v-h))/h;
}

/**
 * Computes the backward difference derivative of the given function
 */
template<typename F>
double differentiate_bd(F&& fun, double v) {
    return differentiate_bd(fun, v, optimal_step(v));
}

/**
 * Computes the central difference derivative of the given function given an arbitrary step size
 */
template<typename F>
double differentiate_cd(F&& fun, double v, double h) {
    // perform forward difference
    return (fun(v+h) - fun(v-h))/(2*h);
}

/**
 * Computes the central difference derivative of the given function
 */
template<typename F>
double differentiate_cd(F&& fun, double v) {
    return differentiate_cd(fun, v, optimal_step(v));
}

/**
 *
 * Computes the n'th derivative for a given function using Newton's difference quotient expanded to an n'th derivative, with a given step `h`
 */
template<typename F>
double differentiate_n(F&& fun, int n, double v, double h) {
    // storage for combinatorial
    int combinatorial_buffer = 1;
    double sum = 0;
    double powh = 1;

    // perform summation over the loop, updating the combinatorial buffer through multiplying by (n-i)/(i+1)
    //
    // also update the buffer for h^n, as it is faster than computing h^n outside the loop
    for (int i = 0; i <= n; ++i) {
        sum += ((n-i) % 2 ? -1 : 1) * combinatorial_buffer * fun(v + (i * h));

        // update combinatorial buffer
        combinatorial_buffer *= (n-i);
        combinatorial_buffer /= (i+1);

        // update power of h
        if (i != 0) powh *= h;
    }

    return sum / powh;
}

/**
 *
 * Computes the n'th derivative for a given function using Newton's difference quotient expanded to an n'th derivative
 */
template<typename F>
double differentiate_n(F&& fun, int n, double v) {
    return differentiate_n(fun, n, v, optimal_step(v, n));
}
