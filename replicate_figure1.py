"""
Replicación de la Figura 1a del paper ARFF_MC
Experimento 1: One-dimensional, linear SDE
True Drift: f(x) = 0.5x
True Diffusion: σ(x) = 0.1
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lstsq
import time

np.random.seed(42)

# =============================================================================
# Parámetros del Experimento 1
# =============================================================================
N = 10000  # número de puntos
h = 0.1    # step size
x_domain = [-1, 1]

# Funciones verdaderas
def true_drift(x):
    return 0.5 * x

def true_diffusion(x):
    return 0.1 * np.ones_like(x)

# =============================================================================
# Generación de datos usando Euler-Maruyama
# =============================================================================
def generate_data(N, h, x_domain):
    x0 = np.random.uniform(x_domain[0], x_domain[1], N)
    dW = np.random.randn(N) * np.sqrt(h)
    x1 = x0 + h * true_drift(x0) + true_diffusion(x0) * dW
    return x0, x1

x0_data, x1_data = generate_data(N, h, x_domain)

# Split train/validation (90/10)
n_train = int(0.9 * N)
x0_train, x0_val = x0_data[:n_train], x0_data[n_train:]
x1_train, x1_val = x1_data[:n_train], x1_data[n_train:]

# Target para el drift: (x1 - x0) / h
y_train = (x1_train - x0_train) / h
y_val = (x1_val - x0_val) / h

# =============================================================================
# Loss function (negative log-likelihood)
# =============================================================================
def compute_loss(x0, x1, h, f_pred, sigma_pred):
    """Calcula la negative log-likelihood loss (Eq. 5 del paper)"""
    D = 1  # dimensión
    Sigma = sigma_pred ** 2
    residual = x1 - x0 - h * f_pred
    loss = 0.5 * (residual ** 2) / (h * Sigma) + 0.5 * np.log(h * Sigma) + 0.5 * D * np.log(2 * np.pi)
    return np.mean(loss)

# Expected minimum loss (con funciones verdaderas)
f_true_val = true_drift(x0_val)
sigma_true_val = true_diffusion(x0_val)
expected_min_loss = compute_loss(x0_val, x1_val, h, f_true_val, sigma_true_val)
print(f"Expected minimum loss: {expected_min_loss:.4f}")

# =============================================================================
# Algorithm 1: ARFF con Metropolis sampling y resampling
# =============================================================================
class ARFFModel:
    def __init__(self, K, D_in=1, D_out=1, lambda_reg=0.002, delta=0.1, gamma=1.0):
        self.K = K
        self.D_in = D_in
        self.D_out = D_out
        self.lambda_reg = lambda_reg
        self.delta = delta
        self.gamma = gamma

        # Inicializar omega como ceros
        self.omega = np.zeros((K, D_in))
        self.beta = np.zeros((K, D_out), dtype=complex)

    def _compute_S(self, x):
        """Matriz de features S donde S[n,k] = exp(i * omega_k · x_n)"""
        # x: (N,) o (N, D_in)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        return np.exp(1j * x @ self.omega.T)  # (N, K)

    def _solve_beta(self, S, y, N):
        """Resuelve el problema de mínimos cuadrados regularizado (Eq. 2)"""
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        # (S^H S + λNI) β = S^H y
        A = S.conj().T @ S + self.lambda_reg * N * np.eye(self.K)
        b = S.conj().T @ y
        beta = np.linalg.solve(A, b)
        return beta

    def predict(self, x):
        """Predicción: Re(Σ β_k exp(i ω_k · x))"""
        S = self._compute_S(x)
        pred = np.real(S @ self.beta)
        return pred.flatten() if pred.shape[1] == 1 else pred

    def fit(self, x, y, x_val, y_val, M_max=500, patience=5):
        """Entrenamiento con Algorithm 1"""
        N = len(x)

        # Inicializar
        S = self._compute_S(x)
        self.beta = self._solve_beta(S, y, N)

        val_losses = []
        times = []
        start_time = time.time()

        # Calcular loss inicial
        pred_val = self.predict(x_val)
        val_loss = np.mean((y_val - pred_val) ** 2)
        val_losses.append(val_loss)
        times.append(time.time() - start_time)

        stagnation_count = 0

        for iteration in range(M_max):
            # Resampling step
            p_resample = np.abs(self.beta.flatten()) / np.sum(np.abs(self.beta))
            j = np.random.choice(self.K, size=self.K, p=p_resample)
            self.omega = self.omega[j].copy()

            # Recalcular S y beta después del resampling
            S = self._compute_S(x)
            self.beta = self._solve_beta(S, y, N)

            # Metropolis proposal
            r_N = np.random.randn(self.K, self.D_in)
            omega_proposal = self.omega + self.delta * r_N

            # Calcular beta* con omega propuesto
            S_star = np.exp(1j * x.reshape(-1, 1) @ omega_proposal.T)
            beta_star = self._solve_beta(S_star, y, N)

            # Metropolis test para cada k
            for k in range(self.K):
                r_U = np.random.uniform()
                ratio = np.abs(beta_star[k, 0]) / (np.abs(self.beta[k, 0]) + 1e-10)
                if ratio ** self.gamma > r_U:
                    self.omega[k] = omega_proposal[k]

            # Recalcular beta con omega actualizado
            S = self._compute_S(x)
            self.beta = self._solve_beta(S, y, N)

            # Validación
            pred_val = self.predict(x_val)
            val_loss = np.mean((y_val - pred_val) ** 2)
            val_losses.append(val_loss)
            times.append(time.time() - start_time)

            # Early stopping
            if len(val_losses) >= patience:
                recent_avg = np.mean(val_losses[-patience:])
                prev_avg = np.mean(val_losses[-2*patience:-patience]) if len(val_losses) >= 2*patience else recent_avg + 1
                if recent_avg >= prev_avg:
                    stagnation_count += 1
                    if stagnation_count >= patience:
                        break
                else:
                    stagnation_count = 0

        return times, val_losses

# =============================================================================
# Adam optimizer (red neuronal shallow con Random Fourier Features)
# =============================================================================
class AdamRFFModel:
    def __init__(self, K, D_in=1, D_out=1, lr=0.001):
        self.K = K
        self.D_in = D_in
        self.D_out = D_out
        self.lr = lr

        # Inicializar parámetros
        self.omega = np.random.randn(K, D_in) * 0.1
        self.beta_real = np.random.randn(K, D_out) * 0.01
        self.beta_imag = np.random.randn(K, D_out) * 0.01

        # Adam parameters
        self.m_omega = np.zeros_like(self.omega)
        self.v_omega = np.zeros_like(self.omega)
        self.m_beta_real = np.zeros_like(self.beta_real)
        self.v_beta_real = np.zeros_like(self.beta_real)
        self.m_beta_imag = np.zeros_like(self.beta_imag)
        self.v_beta_imag = np.zeros_like(self.beta_imag)
        self.t = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8

    def predict(self, x):
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        phase = x @ self.omega.T  # (N, K)
        # Re(β exp(iωx)) = β_real cos(ωx) - β_imag sin(ωx)
        pred = np.cos(phase) @ self.beta_real + np.sin(phase) @ self.beta_imag
        return pred.flatten()

    def _compute_gradients(self, x, y, batch_indices):
        x_batch = x[batch_indices].reshape(-1, 1)
        y_batch = y[batch_indices]

        phase = x_batch @ self.omega.T  # (batch, K)
        cos_phase = np.cos(phase)
        sin_phase = np.sin(phase)

        pred = (cos_phase @ self.beta_real + sin_phase @ self.beta_imag).flatten()
        error = pred - y_batch  # (batch,)

        # Gradientes
        grad_beta_real = (cos_phase.T @ error.reshape(-1, 1)) / len(batch_indices)
        grad_beta_imag = (sin_phase.T @ error.reshape(-1, 1)) / len(batch_indices)

        # Gradiente para omega
        d_pred_d_phase = -sin_phase * self.beta_real.T + cos_phase * self.beta_imag.T  # (batch, K)
        grad_omega = (d_pred_d_phase.T @ (error.reshape(-1, 1) * x_batch)) / len(batch_indices)

        return grad_omega, grad_beta_real, grad_beta_imag

    def _adam_update(self, param, grad, m, v):
        self.t += 1
        m = self.beta1 * m + (1 - self.beta1) * grad
        v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
        m_hat = m / (1 - self.beta1 ** self.t)
        v_hat = v / (1 - self.beta2 ** self.t)
        param = param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return param, m, v

    def fit(self, x, y, x_val, y_val, epochs=200, batch_size=512):
        N = len(x)
        n_batches = N // batch_size

        val_losses = []
        times = []
        start_time = time.time()

        for epoch in range(epochs):
            # Shuffle
            indices = np.random.permutation(N)

            for batch_idx in range(n_batches):
                batch_indices = indices[batch_idx * batch_size:(batch_idx + 1) * batch_size]

                grad_omega, grad_beta_real, grad_beta_imag = self._compute_gradients(x, y, batch_indices)

                self.omega, self.m_omega, self.v_omega = self._adam_update(
                    self.omega, grad_omega, self.m_omega, self.v_omega)
                self.beta_real, self.m_beta_real, self.v_beta_real = self._adam_update(
                    self.beta_real, grad_beta_real, self.m_beta_real, self.v_beta_real)
                self.beta_imag, self.m_beta_imag, self.v_beta_imag = self._adam_update(
                    self.beta_imag, grad_beta_imag, self.m_beta_imag, self.v_beta_imag)

            # Validation loss
            pred_val = self.predict(x_val)
            val_loss = np.mean((y_val - pred_val) ** 2)
            val_losses.append(val_loss)
            times.append(time.time() - start_time)

        return times, val_losses

# =============================================================================
# Entrenar ambos modelos y calcular loss de validación completo
# =============================================================================
K = 2**5  # Layer size = 32

print("\nEntrenando Algorithm 2 (ARFF)...")
arff_model = ARFFModel(K=K, lambda_reg=0.002, delta=0.1, gamma=1.0)
arff_times, arff_mse_losses = arff_model.fit(x0_train, y_train, x0_val, y_val, M_max=500)

# Convertir MSE a negative log-likelihood loss
arff_val_losses = []
for i in range(len(arff_times)):
    # Re-entrenar temporalmente no es necesario, usamos el modelo final
    pass

# Calcular loss final del modelo ARFF
arff_drift_pred = arff_model.predict(x0_val)
# Para la diffusión, usamos la aproximación simple (constante)
residuals = x1_val - x0_val - h * arff_drift_pred
sigma_learned = np.sqrt(np.mean(residuals**2) / h)
arff_final_loss = compute_loss(x0_val, x1_val, h, arff_drift_pred, sigma_learned * np.ones_like(x0_val))

print(f"ARFF final validation loss: {arff_final_loss:.4f}")
print(f"ARFF training time: {arff_times[-1]:.4f} s")

print("\nEntrenando Adam optimizer...")
adam_model = AdamRFFModel(K=K, lr=0.001)
adam_times, adam_mse_losses = adam_model.fit(x0_train, y_train, x0_val, y_val, epochs=200, batch_size=512)

# Calcular loss final del modelo Adam
adam_drift_pred = adam_model.predict(x0_val)
residuals_adam = x1_val - x0_val - h * adam_drift_pred
sigma_learned_adam = np.sqrt(np.mean(residuals_adam**2) / h)
adam_final_loss = compute_loss(x0_val, x1_val, h, adam_drift_pred, sigma_learned_adam * np.ones_like(x0_val))

print(f"Adam final validation loss: {adam_final_loss:.4f}")
print(f"Adam training time: {adam_times[-1]:.4f} s")

# =============================================================================
# Convertir MSE losses a aproximación de validation loss (escala similar al paper)
# =============================================================================
# El paper usa negative log-likelihood, aquí aproximamos la escala
def mse_to_nll_approx(mse_losses, h, base_sigma=0.1):
    """Aproximación de negative log-likelihood desde MSE"""
    nll_losses = []
    for mse in mse_losses:
        # Aproximación: asumiendo sigma cercano al verdadero
        sigma2 = base_sigma**2
        nll = 0.5 * mse * h / sigma2 + 0.5 * np.log(h * sigma2) + 0.5 * np.log(2 * np.pi)
        nll_losses.append(nll)
    return nll_losses

arff_nll = mse_to_nll_approx(arff_mse_losses, h)
adam_nll = mse_to_nll_approx(adam_mse_losses, h)

# =============================================================================
# Figura 1a: Validation Loss vs Training Time
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 6))

ax.axhline(y=expected_min_loss, color='gray', linestyle='--', label='Expected min loss')
ax.plot(adam_times, adam_nll, 'b-o', markersize=3, label='Adam', alpha=0.7)
ax.plot(arff_times, arff_nll, 'r-o', markersize=3, label='Algorithm 2', alpha=0.7)

ax.set_xlabel('Time (s)', fontsize=12)
ax.set_ylabel('Validation Loss', fontsize=12)
ax.set_title('Experiment 1: one-dimensional, linear', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure1a_experiment1.png', dpi=150)
plt.show()

print(f"\nGráfica guardada como 'figure1a_experiment1.png'")

# =============================================================================
# Figura adicional: Comparación de drift aprendido vs verdadero
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

x_test = np.linspace(-1, 1, 100)

# ARFF
ax1 = axes[0]
ax1.plot(x_test, true_drift(x_test), 'b-', linewidth=2, label='true')
ax1.plot(x_test, arff_model.predict(x_test), 'r--', linewidth=2, label='approximated')
ax1.set_xlabel('$x_0$')
ax1.set_ylabel('Drift')
ax1.set_title('Algorithm 2')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Adam
ax2 = axes[1]
ax2.plot(x_test, true_drift(x_test), 'b-', linewidth=2, label='true')
ax2.plot(x_test, adam_model.predict(x_test), 'r--', linewidth=2, label='approximated')
ax2.set_xlabel('$x_0$')
ax2.set_ylabel('Drift')
ax2.set_title('Adam optimizer')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure2_drift_comparison.png', dpi=150)
plt.show()

print("Comparación de drift guardada como 'figure2_drift_comparison.png'")
