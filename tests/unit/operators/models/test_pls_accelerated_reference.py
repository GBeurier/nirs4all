"""Optional JAX references, separate from the SDK's native PLS estimators.

The SIMPLS kernels are the JAX profile of sklearn/simpls.py at 609b9417.
Only the caller selects 64-bit precision, scoped to this comparison.
"""
from functools import partial

import numpy as np
import pytest
from n4m import roles


def _jax_simpls_reference():
    """Lazy import and create JAX SIMPLS functions.

    Returns the JAX-accelerated fit and predict functions.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    @partial(jax.jit, static_argnums=(2,))
    def simpls_fit_jax(
        X: jax.Array,
        Y: jax.Array,
        n_components: int,
    ) -> tuple:
        """JIT-compiled SIMPLS fit using JAX.

        Parameters
        ----------
        X : jax.Array of shape (n_samples, n_features)
            Centered/scaled X matrix.
        Y : jax.Array of shape (n_samples, n_targets)
            Centered/scaled Y matrix.
        n_components : int
            Number of components to extract.

        Returns
        -------
        Tuple containing T, U, W, P, Q, R, B arrays.
        """
        n_samples, n_features = X.shape
        n_targets = Y.shape[1]

        # Initial covariance matrix
        S = X.T @ Y

        def component_step(a, carry):
            S, T, U, W, P, Q, V = carry

            # Get weight as dominant left singular vector of S
            u_svd, s_svd, vh = jnp.linalg.svd(S, full_matrices=False)
            w = u_svd[:, 0]

            # Normalize weight
            w_norm = jnp.linalg.norm(w)
            w = jnp.where(w_norm > 1e-14, w / w_norm, w)

            # Compute X score (NOT normalized for loadings)
            t = X @ w

            # Compute loadings: p = X'*t / (t'*t), q = Y'*t / (t'*t)
            tt = t.T @ t
            tt_safe = jnp.where(tt > 1e-14, tt, 1.0)
            p = (X.T @ t) / tt_safe
            q = (Y.T @ t) / tt_safe

            # Compute u (Y score)
            u = Y @ q
            u_norm = jnp.linalg.norm(u)
            u = jnp.where(u_norm > 1e-14, u / u_norm, u)

            # Store results
            T = T.at[:, a].set(t)
            U = U.at[:, a].set(u)
            W = W.at[:, a].set(w)
            P = P.at[:, a].set(p)
            Q = Q.at[:, a].set(q)

            # Orthogonalize v against previous v's
            v = p.copy()
            # Use masking for previous components
            prev_V = V * jnp.where(jnp.arange(n_components) < a, 1.0, 0.0)
            v = v - prev_V @ (prev_V.T @ p)

            v_norm = jnp.linalg.norm(v)
            v = jnp.where(v_norm > 1e-14, v / v_norm, v)
            V = V.at[:, a].set(v)

            # Deflate S
            S = S - jnp.outer(v, v @ S)

            return S, T, U, W, P, Q, V

        # Initialize arrays
        T = jnp.zeros((n_samples, n_components), dtype=jnp.float64)
        U = jnp.zeros((n_samples, n_components), dtype=jnp.float64)
        W = jnp.zeros((n_features, n_components), dtype=jnp.float64)
        P = jnp.zeros((n_features, n_components), dtype=jnp.float64)
        Q = jnp.zeros((n_targets, n_components), dtype=jnp.float64)
        V = jnp.zeros((n_features, n_components), dtype=jnp.float64)

        # Run component loop
        init_carry = (S, T, U, W, P, Q, V)
        S, T, U, W, P, Q, V = lax.fori_loop(
            0, n_components, component_step, init_carry
        )

        # Compute B coefficients for each component count
        # B[a] = R @ Q.T where R = W @ inv(P.T @ W)
        def compute_B(a, B):
            # Create masks for components up to and including a
            mask = jnp.where(jnp.arange(n_components) <= a, 1.0, 0.0)
            W_a = W * mask
            P_a = P * mask
            Q_a = Q * mask

            # Compute PtW (using masked matrices)
            PtW = P_a.T @ W_a

            # Compute R = W @ inv(PtW) using pseudoinverse for stability
            R_a = W_a @ jnp.linalg.pinv(PtW)

            # B = R @ Q.T
            B_a = R_a @ Q_a.T
            B = B.at[a].set(B_a)
            return B

        B = jnp.zeros((n_components, n_features, n_targets), dtype=jnp.float64)
        B = lax.fori_loop(0, n_components, compute_B, B)

        # Compute final R for transform
        PtW = P.T @ W
        R = W @ jnp.linalg.pinv(PtW)

        return T, U, W, P, Q, R, B

    @jax.jit
    def simpls_predict_jax(
        X: jax.Array,
        X_mean: jax.Array,
        X_std: jax.Array,
        Y_mean: jax.Array,
        Y_std: jax.Array,
        B: jax.Array,
        n_components: int,
    ) -> jax.Array:
        """JIT-compiled SIMPLS predict using JAX.

        Parameters
        ----------
        X : jax.Array of shape (n_samples, n_features)
            Input data.
        X_mean : jax.Array of shape (n_features,)
            Mean of training X.
        X_std : jax.Array of shape (n_features,)
            Std of training X.
        Y_mean : jax.Array of shape (n_targets,)
            Mean of training Y.
        Y_std : jax.Array of shape (n_targets,)
            Std of training Y.
        B : jax.Array of shape (n_components, n_features, n_targets)
            Regression coefficients.
        n_components : int
            Number of components to use.

        Returns
        -------
        Y_pred : jax.Array of shape (n_samples, n_targets)
            Predicted values.
        """
        # Standardize X
        X_centered = (X - X_mean) / X_std

        # Apply regression coefficients
        # B has shape (n_components, n_features, n_targets)
        # We use B[n_components-1] for the coefficients with n_components
        B_coef = B[n_components - 1]
        Y_pred_std = X_centered @ B_coef

        # Inverse transform
        Y_pred = Y_pred_std * Y_std + Y_mean

        return Y_pred

    return simpls_fit_jax, simpls_predict_jax


@pytest.mark.jax
@pytest.mark.parametrize("algorithm", ["simpls", "ikpls1", "ikpls2"])
def test_accelerated_single_response_reference(algorithm):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    X = np.random.default_rng(42).normal(size=(50, 12))
    y = (X[:, :1] - X[:, 2:3]) + 3
    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64  # older jax
    with enable_x64(True):
        train, response, query = map(jnp.asarray, (X[:40], y[:40], X[40:]))
        if algorithm == "simpls":
            fit, predict = _jax_simpls_reference()
            x_mean, y_mean = train.mean(0), response.mean(0)
            x_sd, y_sd = train.std(0, ddof=1), response.std(0, ddof=1)
            *_, coefficients = fit((train - x_mean) / x_sd, (response - y_mean) / y_sd, 2)
            expected = predict(query, x_mean, x_sd, y_mean, y_sd, coefficients, 2)
            model = roles.PLSRegression(n_components=2, solver="simpls")
        else:
            ikpls = pytest.importorskip("ikpls.jax")
            reference = ikpls.PLS(algorithm=int(algorithm[-1]), center_X=True, center_Y=True, scale_X=True, scale_Y=True)
            reference.fit(train, response, A=2)
            expected = reference.predict(query, n_components=2)
            model = roles.PLSRegression(n_components=2, solver="kernel_algorithm", kernel_variant=algorithm)

    observed = model.fit(X[:40], y[:40]).predict(X[40:])
    np.testing.assert_allclose(observed.ravel(), np.asarray(expected).ravel(), rtol=0, atol=1e-10)
