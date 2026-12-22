# Textbook formulas written in base R. They call neither nirs4all nor n4m, so
# they are an independent reference for the numbers that those packages return.
# Every function takes rows as spectra.

ref_snv <- function(X) t(apply(X, 1L, function(x)
  (x - mean(x)) / sqrt(mean((x - mean(x))^2))))

# Each point is standardized with the statistics of its centred window; the
# spectrum is extended with a constant on both sides.
ref_local_snv <- function(X, window, constant) {
  half <- (window - 1L) / 2L
  t(apply(X, 1L, function(x) {
    padded <- c(rep(constant, half), x, rep(constant, half))
    vapply(seq_along(x), function(j) {
      local <- padded[j:(j + window - 1L)]
      (x[[j]] - mean(local)) / sqrt(mean((local - mean(local))^2))
    }, numeric(1))
  }))
}

# Robust spread: k times the median distance to the centre, which is the median
# of the spectrum, or zero when the spectrum is not centred.
ref_robust_snv <- function(X, k, centred = TRUE) t(apply(X, 1L, function(x) {
  x <- x - if (centred) stats::median(x) else 0
  x / (k * stats::median(abs(x)))
}))

ref_trapezoid_area <- function(X) t(apply(X, 1L, function(x)
  x / sum((x[-1L] + x[-length(x)]) / 2)))

ref_detrend <- function(X, degree) {
  basis <- outer(seq_len(ncol(X)), 0:degree, `^`)
  t(apply(X, 1L, function(x) stats::lm.fit(basis, x)$residuals))
}

# x = offset + slope * reference + polynomial + residual, corrected to
# reference + residual / slope. Degree 0 is multiplicative scatter correction.
ref_scatter_correction <- function(X, reference, degree = 0L) {
  basis <- cbind(reference, outer(seq_along(reference) / length(reference),
                                  0:degree, `^`))
  t(apply(X, 1L, function(x) {
    fit <- stats::lm.fit(basis, x)
    reference + fit$residuals / fit$coefficients[[1L]]
  }))
}

# Least-squares polynomial in each window; the first and last points are read
# on the polynomial of the first and last complete window.
ref_savgol <- function(X, window, degree) {
  p <- ncol(X)
  half <- (window - 1L) / 2L
  t(apply(X, 1L, function(x) vapply(seq_len(p), function(j) {
    centre <- min(max(j, half + 1L), p - half)
    at <- (centre - half):(centre + half)
    fit <- stats::lm.fit(outer(at - centre, 0:degree, `^`), x[at])
    sum(fit$coefficients * (j - centre)^(0:degree))
  }, numeric(1))))
}

# Single-response PLS by deflation (Wold's algorithm), in the units of X and y.
# With scale = TRUE, both are divided by their standard deviations for the fit.
# `shrink` changes each weight vector before it is used.
ref_pls_coefficients <- function(X, y, components, scale = TRUE, shrink = identity) {
  spread <- if (scale) apply(X, 2L, stats::sd) else rep(1, ncol(X))
  E <- sweep(sweep(X, 2L, colMeans(X)), 2L, spread, "/")
  f <- y - mean(y)
  W <- P <- matrix(0, ncol(X), components)
  q <- numeric(components)
  for (a in seq_len(components)) {
    w <- shrink(drop(crossprod(E, f)))
    w <- w / sqrt(sum(w^2))
    t <- drop(E %*% w)
    W[, a] <- w
    P[, a] <- crossprod(E, t) / sum(t^2)
    q[[a]] <- sum(f * t) / sum(t^2)
    E <- E - tcrossprod(t, P[, a])
    f <- f - q[[a]] * t
  }
  drop(W %*% solve(crossprod(P, W), q)) / spread
}

ref_linear_predict <- function(X, y, newdata, coefficients)
  unname(mean(y) + drop(sweep(newdata, 2L, colMeans(X)) %*% coefficients))

ref_pls_predict <- function(X, y, newdata, components, scale = TRUE)
  ref_linear_predict(X, y, newdata,
                     ref_pls_coefficients(X, y, components, scale))

# Group PLS (Liquet et al. 2016): every component keeps the groups of variables
# with the largest mean weight and lowers them by that of the best dropped group.
ref_group_pls_predict <- function(X, y, newdata, components, groups, keep) {
  shrink <- function(w) {
    size <- stats::ave(w, groups, FUN = length)
    norm <- sqrt(stats::ave(w^2, groups, FUN = sum))
    strength <- tapply(norm / sqrt(size), groups, `[[`, 1L)
    limit <- c(0, sort(strength))[[length(strength) - keep + 1L]]
    w * pmax(0, 1 - limit * sqrt(size) / norm)
  }
  ref_linear_predict(X, y, newdata,
                     ref_pls_coefficients(X, y, components, shrink = shrink))
}

# PLS on the residuals of the previous rounds, each damped by the rate.
ref_boosted_pls_predict <- function(X, y, newdata, components, rounds, rate) {
  prediction <- mean(y)
  residual <- y - mean(y)
  for (round in seq_len(rounds)) {
    b <- ref_pls_coefficients(X, residual, components, scale = FALSE)
    prediction <- prediction + rate * ref_linear_predict(X, residual, newdata, b)
    residual <- residual - rate * ref_linear_predict(X, residual, X, b)
  }
  prediction
}

# Unscaled PLS coefficients, shrunk as one group by l1, then smoothed four
# times: each interior coefficient moves towards the mean of its neighbours.
ref_fused_pls_predict <- function(X, y, newdata, components, l1, fusion) {
  b <- ref_pls_coefficients(X, y, components, scale = FALSE)
  b <- b * max(0, 1 - l1 / sqrt(sum(b^2)))
  inner <- seq(2L, length(b) - 1L)
  mix <- fusion / (1 + fusion)
  for (pass in 1:4)
    b[inner] <- (1 - mix) * b[inner] + mix * (b[inner - 1L] + b[inner + 1L]) / 2
  ref_linear_predict(X, y, newdata, b)
}

# Domain-invariant PLS (Nikzad-Langerodi et al. 2018): each weight vector is
# penalized by the absolute difference between the source and target
# covariances; predictions are centred on the target domain.
ref_domain_invariant_pls_predict <- function(X, y, target, newdata, components,
                                             lambda) {
  centre <- colMeans(target)
  E <- sweep(X, 2L, colMeans(X))
  G <- sweep(target, 2L, centre)
  f <- y - mean(y)
  W <- P <- matrix(0, ncol(X), components)
  q <- numeric(components)
  for (a in seq_len(components)) {
    gap <- eigen(crossprod(E) / nrow(E) - crossprod(G) / nrow(G), symmetric = TRUE)
    penalty <- gap$vectors %*% (abs(gap$values) * t(gap$vectors))
    w <- solve(diag(ncol(X)) + lambda / sum(f^2) * penalty, crossprod(E, f))
    w <- drop(w) / sqrt(sum(w^2))
    t <- drop(E %*% w)
    u <- drop(G %*% w)
    W[, a] <- w
    P[, a] <- crossprod(E, t) / sum(t^2)
    q[[a]] <- sum(f * t) / sum(t^2)
    E <- E - tcrossprod(t, P[, a])
    G <- G - tcrossprod(u, crossprod(G, u) / sum(u^2))
    f <- f - q[[a]] * t
  }
  b <- W %*% solve(crossprod(P, W), q)
  unname(mean(y) + drop(sweep(newdata, 2L, centre) %*% b))
}

# Minimizes ||y - Xb||^2 + lambda ||b||^2 on centred data.
ref_ridge_predict <- function(X, y, newdata, lambda) {
  centre <- colMeans(X)
  Z <- sweep(X, 2L, centre)
  b <- solve(crossprod(Z) + diag(lambda, ncol(X)), crossprod(Z, y - mean(y)))
  unname(mean(y) + drop(sweep(newdata, 2L, centre) %*% b))
}

# Kennard-Stone: the two most distant rows, then repeatedly the row that is
# farthest from the rows already chosen. D holds the distances between rows.
ref_max_min_rows <- function(D, size) {
  chosen <- rev(as.integer(arrayInd(which.max(D), dim(D))))
  while (length(chosen) < size) {
    left <- setdiff(seq_len(nrow(D)), chosen)
    nearest <- apply(D[left, chosen, drop = FALSE], 1L, min)
    chosen <- c(chosen, left[[which.max(nearest)]])
  }
  chosen
}
