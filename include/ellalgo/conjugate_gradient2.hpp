/**
 * @file conjugate_gradient2.hpp
 * @brief Alternative conjugate gradient method for solving linear systems
 *
 * This header provides an alternative entry point for the conjugate gradient
 * method that takes the initial guess by reference and uses operator
 * overloading for the matrix-vector product. The iteration loop itself is
 * shared with `conjugate_gradient.hpp`.
 */

#pragma once

#include "conjugate_gradient.hpp"

/**
 * Solves a system of linear equations \f$Ax = b\f$ using the Conjugate Gradient method.
 *
 * The update at each iteration \f$k\f$:
 * @f[
 *     \alpha_k = \frac{r_k^T r_k}{d_k^T A d_k}, \qquad
 *     x_{k+1} = x_k + \alpha_k d_k
 * @f]
 * @f[
 *     r_{k+1} = r_k - \alpha_k A d_k, \qquad
 *     \beta_k = \frac{r_{k+1}^T r_{k+1}}{r_k^T r_k}, \qquad
 *     d_{k+1} = r_{k+1} + \beta_k d_k
 * @f]
 *
 * @tparam Matrix The type of the matrix A.
 * @tparam Vector The type of the vectors b and x_vector.
 * @param A The matrix A in the system of linear equations Ax = b.
 * @param b The right-hand side vector b in the system of linear equations Ax = b.
 * @param x_vector The initial guess for the solution vector. This vector will be updated
 * in-place.
 * @param tol The tolerance for the residual norm, used as the stopping criterion.
 * @param max_iter The maximum number of iterations to perform.
 * @return The solution vector.
 * @throws ConvergenceError if the Conjugate Gradient method does not converge after the maximum
 * number of iterations.
 */
template <typename Matrix, typename Vector>
inline Vector conjugate_gradient2(const Matrix& A, const Vector& b, Vector& x_vector,
                                  double tol = 1e-5, int max_iter = 1000) {
    x_vector = ellalgo::detail::conjugate_gradient_impl(b, x_vector, tol, max_iter,
                                                        [&A](const Vector& v) { return A * v; });
    return x_vector;
}
