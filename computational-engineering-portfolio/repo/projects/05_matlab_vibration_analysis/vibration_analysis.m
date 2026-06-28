% Vibration Analysis — Multi-DOF System
% ========================================
% Computes natural frequencies, mode shapes, and forced response for a
% multi-degree-of-freedom lumped mass-spring-damper system.
%
% System: n masses connected in series with springs and dampers
%         subject to harmonic excitation on the first mass.
%
% Physics: [M]{ü} + [C]{u̇} + [K]{u} = {F(t)}
%
% Methods used:
%   - Eigen-decomposition for natural frequencies and mode shapes
%   - Modal superposition for frequency response
%   - Numerical integration (ode45) for time-domain response
%
% Author: Portfolio Project

clear; clc; close all;

%% ── System Parameters ────────────────────────────────────────────────────

n  = 4;                          % number of DOFs (masses)
m  = 10 * ones(n, 1);           % mass vector [kg]
k  = 5e4 * ones(n+1, 1);        % spring stiffness [N/m]  (n+1 springs)
zeta = 0.03;                     % modal damping ratio (uniform)

F0 = 100;                        % excitation amplitude [N]
omega_range = linspace(1, 200, 500);  % frequency sweep [rad/s]

%% ── Assemble M and K Matrices ────────────────────────────────────────────

M = diag(m);

K = zeros(n);
for i = 1:n
    K(i,i) = k(i) + k(i+1);
    if i > 1,   K(i,i-1) = -k(i);   end
    if i < n,   K(i,i+1) = -k(i+1); end
end

fprintf('Mass matrix M:\n'); disp(M)
fprintf('Stiffness matrix K:\n'); disp(K)

%% ── Eigenvalue Analysis ──────────────────────────────────────────────────

[Phi, Lambda] = eig(K, M);           % generalised eigenproblem
omega_n = sqrt(diag(Lambda));        % natural frequencies [rad/s]
f_n     = omega_n / (2 * pi);        % [Hz]

% Normalise mode shapes (mass-normalised)
for r = 1:n
    Phi(:,r) = Phi(:,r) / sqrt(Phi(:,r)' * M * Phi(:,r));
end

fprintf('\n── Natural Frequencies ──\n')
for r = 1:n
    fprintf('  Mode %d: ωₙ = %6.2f rad/s  (fₙ = %5.2f Hz)\n', r, omega_n(r), f_n(r));
end

%% ── Rayleigh Damping ─────────────────────────────────────────────────────
% Use first two modes to determine α, β (Rayleigh coefficients)

w1 = omega_n(1); w2 = omega_n(2);
A  = 0.5 * [1/w1, w1; 1/w2, w2];
ab = A \ [zeta; zeta];
alpha_R = ab(1); beta_R = ab(2);
C = alpha_R * M + beta_R * K;

fprintf('\nRayleigh damping: α=%.4f, β=%.6f\n', alpha_R, beta_R)

%% ── Frequency Response (FRF) ─────────────────────────────────────────────

F_vec = zeros(n, 1);
F_vec(1) = F0;                       % excite first mass

H = zeros(n, length(omega_range));   % FRF matrix
for idx = 1:length(omega_range)
    omega = omega_range(idx);
    Z = -omega^2 * M + 1i * omega * C + K;
    H(:, idx) = Z \ F_vec;           % complex displacement
end

%% ── Time-Domain Response (ode45) ─────────────────────────────────────────

omega_exc = omega_n(1) * 0.95;       % near-resonance excitation
t_span  = [0, 10];
y0      = zeros(2*n, 1);             % [u; u_dot]

odefun = @(t, y) state_space_rhs(t, y, M, C, K, F_vec, omega_exc);
opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-9);
[t_sol, y_sol] = ode45(odefun, t_span, y0, opts);
u_sol = y_sol(:, 1:n);               % displacements

%% ── Plots ────────────────────────────────────────────────────────────────

figure('Name', 'Vibration Analysis', 'Units', 'normalized', 'Position', [0.05 0.05 0.9 0.85]);
colormap(lines(n));

% Mode shapes
subplot(2, 3, [1, 2]);
x_dof = 1:n;
hold on;
leg_entries = {};
for r = 1:n
    plot(x_dof, Phi(:,r), '-o', 'LineWidth', 2, 'MarkerSize', 6);
    leg_entries{end+1} = sprintf('Mode %d  (ωₙ=%.1f rad/s)', r, omega_n(r));
end
hold off;
grid on; xlabel('DOF'); ylabel('Modal amplitude');
title('Mode Shapes (mass-normalised)');
legend(leg_entries, 'Location', 'best', 'FontSize', 8);

% FRF — magnitude
subplot(2, 3, 3);
for i = 1:n
    semilogy(omega_range, abs(H(i,:)), 'LineWidth', 1.5); hold on;
end
for r = 1:n
    xline(omega_n(r), '--k', sprintf('ωₙ%d', r), 'LabelVerticalAlignment', 'bottom');
end
hold off;
grid on; xlabel('ω [rad/s]'); ylabel('|H| [m/N]');
title('Frequency Response Function');

% Time-domain displacement of mass 1
subplot(2, 3, 4);
plot(t_sol, u_sol(:,1) * 1e3, 'LineWidth', 1.5);
grid on; xlabel('t [s]'); ylabel('u₁ [mm]');
title(sprintf('Time Response — Mass 1 (ω_{exc} = %.1f rad/s)', omega_exc));

% FRF phase for mass 1
subplot(2, 3, 5);
plot(omega_range, angle(H(1,:)) * 180 / pi, 'LineWidth', 1.5);
grid on; xlabel('ω [rad/s]'); ylabel('Phase [°]');
title('Phase — Mass 1 FRF');
ylim([-185, 5]);

% Damping ratios by mode (from Rayleigh)
subplot(2, 3, 6);
zeta_modes = alpha_R ./ (2 * omega_n) + beta_R * omega_n / 2;
bar(1:n, zeta_modes * 100);
grid on; xlabel('Mode'); ylabel('ζ [%]');
title('Modal Damping Ratios (Rayleigh)');

sgtitle('Multi-DOF Vibration Analysis', 'FontSize', 14, 'FontWeight', 'bold');

saveas(gcf, 'results/vibration_analysis.png');
fprintf('\nPlot saved to results/vibration_analysis.png\n');

%% ── Helper Function ──────────────────────────────────────────────────────

function dydt = state_space_rhs(t, y, M, C, K, F, omega_exc)
    n   = size(M, 1);
    u   = y(1:n);
    du  = y(n+1:end);
    F_t = F * sin(omega_exc * t);
    ddu = M \ (F_t - C * du - K * u);
    dydt = [du; ddu];
end
