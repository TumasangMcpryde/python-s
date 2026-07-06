import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from fractions import Fraction
import matplotlib.patches as mpatches
import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings("ignore")

def parse_entry(s: str):
    s = s.strip()
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"Invalid entry: '{s}'")
    
def get_matrix_from_user() -> np.ndarray:
    print("\n" + "-" * 60)
    print("Enter the augmented matrix (one row per line, entries separated by spaces).")
    print("-" * 60)
    while True:
        try:
            n = int(input("Dimensinon n (size of n*n matrix A): ").strip())
            if n <= 1:
                raise ValueError
            break
        except ValueError:
                print("Invalid input. Please enter a positive integer greater than 1.")
    A = np.zeros((n, n), dtype=complex)
    print(f"Enter the entries of the {n}x{n} matrix A:")
    print("Each entry can be a fraction (e.g., '1/2') or a decimal (e.g., '0.5').")
    for i in range(n):
        while True:
                raw = input(f"Row {i + 1}: ").strip()
                parts = raw.split()
                if len(parts) != n:
                    print(f"Please enter exactly {n} entries for this row.")
                    continue
                try:
                     row = [parse_entry(p) for p in parts]
                     A[i] = row
                     break
                except ValueError as e:
                    print(e)
    return A
def get_initial_ccondition(n: int) -> np.ndarray:
    print(f"\n Enter the initial condition vector (length {n}):")
    while True:
                raw = input(" *(0): ").strip()
                parts = raw.split()
                if len(parts) != n:
                    print(f"Please enter exactly {n} entries for the initial condition.")
                    continue
                try:
                     x0 = np.array([parse_entry(p) for p in parts])
                     return x0
                except ValueError as e:
                     print(e)
def get_time_points() -> tuple:
        print("\nEnter the time points (t0, t1, t2, ...), separated by spaces:")
        while True:
                try:
                     t0 = int(input("t0 (initial time): ").strip() or "0")
                     tf = int(input("tf (final time): ").strip() or "10")
                     if tf <= t0:
                          print("Final time must be greater than initial time. Please try again.")
                          continue
                     return t0, tf
                except ValueError:
                     print("Invalid input. Please enter numeric numbers for time points.")
def compute_characteristic_polynomial(A: np.ndarray) -> sp.Poly:
        n = A.shape[0]
        lam = sp.Symbol('λ')
        A_sym = sp.Matrix([[sp.Rational(A[i, j].real)  
                            if abs(A[i, j].imag) < 1e-12 
                            else sp.nsimplify(A[i, j], rational=False)
                             for j in range(n)] for i in range(n)])
                             
        char_matrix = A_sym - lam * sp.eye(n)
        char_poly = char_matrix.det()
        char_poly_expanded = sp.expand(char_poly)

        # Solve for the roots of the characteristic polynomial
        eigenvalues_sym = sp.solve(char_poly_expanded, lam)   
        return lam, char_poly_expanded, eigenvalues_sym
def classify_eigenvalues(eigenvalues_sym):
    evs = [complex(evs) for evs in eigenvalues_sym]
    real_evs = [e for e in evs if abs(e.imag) < 1e-9]
    complex_evs = [e for e in evs if abs(e.imag) >= 1e-9]

    from collections import Counter
    rounded = [round(e.real, 8)+ round(e.imag, 8)*1j for e in evs]
    counts = Counter(rounded)
    repeated =[e for e, c in counts.items() if c > 1]

    return{
          'all': evs,
        "real": real_evs,
        "complex": complex_evs,
        "repeated": repeated
    }
# Diagonalization
def is_diagonizable(A: np.ndarray, eigenvalues_sym) -> bool:
    n = A.shape[0]
    A_sym = sp.Matrix([[sp.simplify(A[i, j], rational=True) 
                        for j in range(n)] 
                       for i in range(n)])
    return A_sym.is_diagonalizable()
def diagonalize_matrix(A: np.ndarray, eigenvalues_sym):
    n = A.shape[0]
    A_sym = sp.Matrix([[sp.simplify(A[i, j], rational=True) 
                        for j in range(n)]
                          for i in range(n)])
    P_sym, D_sym = A_sym.diagonalize()
    P_inv_sym = P_sym.inv()
    to_np = lambda M: np.array(M.tolist(), dtype=complex)
    return to_np(P_sym), to_np(D_sym), to_np(P_inv_sym)
def jordan_form(A: np.ndarray):
    n = A.shape[0]
    A_sym = sp.Matrix([[sp.simplify(A[i, j], rational=True) 
                        for j in range(n)]
                         for i in range(n)])
    J_sym, P_sym = A_sym.jordan_form()
    P_inv_sym = P_sym.inv()
    to_np = lambda M: np.array(M.tolist(), dtype=complex)
    return to_np(J_sym), to_np(P_sym), to_np(P_inv_sym)

def matrix_exponential_diag(P: np.ndarray, D: np.ndarray, P_inv: np.ndarray, t: float) -> np.ndarray:
    eDt = np.diag(np.exp(np.diag(D) * t))
    return P @ eDt @ P_inv

def matrix_exponential_jordan(P: np.ndarray, J: np.ndarray, P_inv: np.ndarray, t: float) -> np.ndarray:
    from scipy.linalg import expm
    return P @ expm(J * t) @ P_inv

def build_solution(A: np.ndarray, x0: np.ndarray, diag: bool, P, D_or_J, P_inv):
    if diag:
        def x_of_t(t):
            eAt= matrix_exponential_diag(P, D_or_J, P_inv, t)
            return eAt @ x0 
    else:
          def x_of_t(t):
                eAt = matrix_exponential_jordan(P, D_or_J, P_inv, t)
                return eAt @ x0
    return x_of_t

def stability_analysis(eigenvalues: list) -> dict:
    real_parts = [ev.real for ev in eigenvalues]
    max_re = max(real_parts)
    min_re = min(real_parts)
    if max_re < -1e-9:
         status = "Asymptotically Stable"
         detail = ("All eigenvalues have negative real parts. Solutions decay" \
         " to zero as t → ∞.")
         color = 'green'
    elif min_re > 1e-9:
        status = "Unstable"
        detail = ("At least one eigenvalue has a positive real part. Solutions grow" )
        color = 'red'
    else:
        status = "Marginally Stable"
        detail = ("Eigenvalues have a zero real parts  oscillatory or constant solutions")
        color = 'orange'
    return {"status": status, "detail": detail, "color": color,
            "real_parts": real_parts}

def format_solution_string(eigenvalues_sym, P_sym_like, n: int, diag: bool):
    lines = ["\nGeneral Solution x(t):"]
    for i, ev in enumerate(eigenvalues_sym):
        ev_c = complex(ev)
        re, im = round(ev_c.real, 8), round(ev_c.imag, 8)
        if abs(im) < 1e-9:
            lines.append(f"x{i+1}(t)=c_{i+1} .k_{i+1}. e^{{ {re:+g} t}}")
        else:
            lines.append(f"x{i+1}(t)=e^{{ ({re:+g} {im:+g}j) t}}. " f"[A_{i+1} cos({im:.4g} t) + B_{i+1} sin({im:.4g} t)]")

    if not diag:
            lines.append("\nNote: The presence of repeated eigenvalues may lead to additional polynomial terms in the solution.")
    return "\n".join(lines)

def plot_phase_portrait(A: np.ndarray, x0: np.ndarray, t0: float, tf: float, x_of_t, stability_info: dict, eigenvslues: list,
                        output_dir: str):
    n = A.shape[0]
    
    t_values = np.linspace(t0, tf, 1000)
    traj = np.array([x_of_t(t).real for t in t_values])
    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor('#0d1117')
    title_color = '#36edf3'

    axis_color = '#8b949e'
    grid_color = '#30363d'
    traj_color = '#58a6ff'
    stable_color = '#3fb950'
    unstable_color = '#f85149'
    neutral_color = '#d29922'
    ev_color = stable_color if stability_info['color'] == 'green' else(unstable_color if stability_info['color'] == 'red' else neutral_color)
    ax1 = fig.add_subplot(2,2 , (1,3))
    ax1.set_facecolor('#0d1117')

     # Draw vector field for 2D; for n>2 project onto first two dims
    x1r = np.linspace(traj[:, 0].min() * 1.5 - 1, traj[:, 0].max() * 1.5 + 1, 16)
    x2r = np.linspace(traj[:, 1].min() * 1.5 - 1, traj[:, 1].max() * 1.5 + 1, 16) \
          if n >= 2 else np.linspace(-3, 3, 16)
    X1, X2 = np.meshgrid(x1r, x2r)
 
    # Compute velocity field (project)
    dX1 = A[0, 0] * X1 + (A[0, 1] * X2 if n >= 2 else 0)
    dX2 = (A[1, 0] * X1 + A[1, 1] * X2) if n >= 2 else np.zeros_like(X1)
    speed = np.sqrt(dX1**2 + dX2**2) + 1e-10
    ax1.streamplot(X1.real, X2.real, (dX1 / speed).real, (dX2 / speed).real,
                   color=axis_color, linewidth=0.5, density=1.2, arrowsize=0.8)
 
    # Solution curve
    ax1.plot(traj[:, 0], traj[:, 1] if n >= 2 else np.zeros(500),
             color=traj_color, lw=2.5, zorder=5, label='Solution trajectory')
    ax1.scatter([x0[0].real], [x0[1].real if n >= 2 else 0],
                color='#f0883e', s=100, zorder=6, label=r'$x(0)$ – initial condition')
    ax1.scatter([0], [0], color=ev_color, s=80, marker='*', zorder=6,
                label=f'Equilibrium ({stability_info["status"].split()[0]})')
 
    dim_label = " (projected to x₁–x₂)" if n > 2 else ""
    ax1.set_title(f'Phase Portrait{dim_label}', color=title_color, fontsize=13, pad=10)
    ax1.set_xlabel('x₁', color=axis_color)
    ax1.set_ylabel('x₂', color=axis_color)
    ax1.tick_params(colors=axis_color)
    ax1.spines[:].set_color(grid_color)
    ax1.grid(True, color=grid_color, linewidth=0.5)
    ax1.axhline(0, color=axis_color, lw=0.6)
    ax1.axvline(0, color=axis_color, lw=0.6)
    leg = ax1.legend(facecolor='#161b22', edgecolor=grid_color,
                     labelcolor=title_color, fontsize=9)
 
    # ── Subplot 2: Time Evolution ─────────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor('#161b22')
    colors_comp = ['#58a6ff', '#3fb950', '#f0883e', '#bc8cff',
                   '#f85149', '#d29922', '#39d353', '#ff7b72']
    for i in range(n):
        ax2.plot(t_values, traj[:, i], color=colors_comp[i % len(colors_comp)],
                 lw=2, label=f'x₂{"₁₂₃₄₅₆₇₈₉"[i] if i < 9 else str(i+1)}(t)')
    ax2.set_title('Time Evolution of Components', color=title_color, fontsize=12, pad=8)
    ax2.set_xlabel('t', color=axis_color)
    ax2.set_ylabel('xᵢ(t)', color=axis_color)
    ax2.tick_params(colors=axis_color)
    ax2.spines[:].set_color(grid_color)
    ax2.grid(True, color=grid_color, linewidth=0.5)
    ax2.axhline(0, color=axis_color, lw=0.4)
    ax2.legend(facecolor='#161b22', edgecolor=grid_color,
               labelcolor=title_color, fontsize=9)
 
    # ── Subplot 3: Eigenvalue Plot (complex plane) ────────────────────────────
    ax3 = fig.add_subplot(2, 2, 4)
    ax3.set_facecolor('#161b22')
    for ev in eigenvslues:
        re, im = ev.real, ev.imag
        col = stable_color if re < -1e-9 else \
              (unstable_color if re > 1e-9 else neutral_color)
        ax3.scatter([re], [im], color=col, s=120, zorder=5,
                    edgecolors='white', linewidths=0.5)
        ax3.annotate(f'  λ={re:+.3g}{"" if abs(im)<1e-9 else f"{im:+.3g}i"}',
                     (re, im), color=title_color, fontsize=8)
    ax3.axvline(0, color=axis_color, lw=1, ls='--')
    ax3.axhline(0, color=axis_color, lw=1, ls='--')
    ax3.set_title('Eigenvalues in Complex Plane', color=title_color, fontsize=12, pad=8)
    ax3.set_xlabel('Re(λ)', color=axis_color)
    ax3.set_ylabel('Im(λ)', color=axis_color)
    ax3.tick_params(colors=axis_color)
    ax3.spines[:].set_color(grid_color)
    ax3.grid(True, color=grid_color, linewidth=0.5)
 
    stable_patch   = mpatches.Patch(color=stable_color,   label='Stable  Re(λ)<0')
    unstable_patch = mpatches.Patch(color=unstable_color, label='Unstable Re(λ)>0')
    neutral_patch  = mpatches.Patch(color=neutral_color,  label='Neutral Re(λ)=0')
    ax3.legend(handles=[stable_patch, unstable_patch, neutral_patch],
               facecolor='#161b22', edgecolor=grid_color,
               labelcolor=title_color, fontsize=8)
 
    # ── Master title ──────────────────────────────────────────────────────────
    stab_str   = stability_info['status']
    stab_clr   = ev_color
    fig.suptitle(f"Linear ODE System  x'= Ax   |   Stability: {stab_str}",
                 color=stab_clr, fontsize=14, fontweight='bold', y=0.98)
 
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_dir, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  ✔  Phase portrait saved → {output_dir}")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 – PRINT REPORT
# ─────────────────────────────────────────────────────────────────────────────
 
def print_matrix(label: str, M: np.ndarray, tol: float = 1e-9):
    """Pretty-print a matrix, suppressing tiny imaginary parts."""
    print(f"\n  {label}:")
    for row in M:
        entries = []
        for v in row:
            re, im = v.real, v.imag
            if abs(im) < tol:
                entries.append(f"{re:>10.4g}")
            else:
                sign = '+' if im >= 0 else '-'
                entries.append(f"{re:>8.4g}{sign}{abs(im):.4g}i")
        print("    [" + "  ".join(entries) + " ]")
 
 
def print_separator(char='─', width=60):
    print("  " + char * width)
 
 
def full_report(A, x0, eigenvalues_sym, ev_class,
                char_poly, lam_sym,
                diag_flag, P, D_or_J, P_inv,
                stability_info, sol_str, t0, tf):
    """Print all analytical results to terminal."""
    n = A.shape[0]
    print("\n")
    print_separator('═')
    print("  SOLUTION REPORT")
    print_separator('═')
 
    # 1. System
    print("\n  1. SYSTEM  x'(t) = A x(t)")
    print_matrix("Coefficient matrix  A", A)
    print(f"\n  Initial condition  x(0) = {x0.real}")
 
    # 2. Characteristic equation
    print_separator()
    print("\n  2. CHARACTERISTIC EQUATION  det(A − λI) = 0")
    print(f"\n     {sp.latex(char_poly)} = 0")
    print(f"\n     p(λ) = {char_poly}")
 
    # 3. Eigenvalues
    print_separator()
    print("\n  3. EIGENVALUES")
    for i, ev in enumerate(eigenvalues_sym):
        ev_c = complex(ev)
        kind = "real" if abs(ev_c.imag) < 1e-9 else "complex"
        print(f"     λ_{i+1} = {ev}   ({kind})")
 
    if ev_class['complex']:
        print("\n  Complex eigenvalues (α ± βi):")
        seen = set()
        for ev in ev_class['complex']:
            key = (round(ev.real, 6), abs(round(ev.imag, 6)))
            if key not in seen:
                seen.add(key)
                print(f"     α = {ev.real:+.6g},  β = {abs(ev.imag):.6g}")
                print(f"     → real solution involves  e^{{{ev.real:+.4g}t}} cos({abs(ev.imag):.4g}t)"
                      f"  and  e^{{{ev.real:+.4g}t}} sin({abs(ev.imag):.4g}t)")
 
    if ev_class['repeated']:
        print("\n  ⚠  Repeated eigenvalues detected:", ev_class['repeated'])
 
    # 4. Diagonalization / JCF
    print_separator()
    if diag_flag:
        print("\n  4. DIAGONALIZATION  A = P D P⁻¹  (Theorem 5.1, Chapter 3)")
        print_matrix("Modal matrix  P  (eigenvectors as columns)", P)
        print_matrix("Diagonal matrix  D  (eigenvalues on diagonal)", D_or_J)
        print_matrix("Inverse  P⁻¹", P_inv)
    else:
        print("\n  4. JORDAN CANONICAL FORM  A = P J P⁻¹")
        print("     (Matrix is DEFECTIVE – not fully diagonalizable)")
        print_matrix("Transformation  P", P)
        print_matrix("Jordan matrix  J", D_or_J)
        print_matrix("Inverse  P⁻¹", P_inv)
 
    # 5. Matrix exponential
    print_separator()
    print("\n  5. MATRIX EXPONENTIAL  e^{At} = P e^{Dt} P⁻¹")
    print("     (Series definition: e^{At} = I + At + A²t²/2! + …)")
    eAt_t1 = (matrix_exponential_diag if diag_flag else matrix_exponential_jordan)(P, D_or_J, P_inv, 1.0)
    print_matrix("e^{A·1}  (evaluated at t=1)", eAt_t1)
 
    # 6. General solution (exponential form)
    print_separator()
    print("\n  6. GENERAL SOLUTION (exponential form)")
    print(sol_str)
 
    # 7. Stability
    print_separator()
    print("\n  7. STABILITY ANALYSIS (Chapter 3, §3.3)")
    print(f"\n     Status : {stability_info['status']}")
    print(f"     Detail : {stability_info.get('detail')}")
    print(f"     Re(λ)  : {[round(r, 4) for r in stability_info['real_parts']]}")
 
    print_separator('═')
 
 
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 – MAIN
# ─────────────────────────────────────────────────────────────────────────────
 
def main():
    print("\n" + "═" * 62)
    print("  SOLVER: Linear ODEs by Diagonalization")
    print("═" * 62)
 
    # ── Input ──────────────────────────────────────────────────────────────
    A  = get_matrix_from_user()
    x0 = get_initial_ccondition(A.shape[0])
    t0, tf = get_time_points()
    t0 = float(t0)
    tf = float(tf)
    n = A.shape[0]
 
    print("\n  Processing …")
 
    # ── Characteristic equation & eigenvalues ──────────────────────────────
    lam_sym, char_poly, eigenvalues_sym = compute_characteristic_polynomial(A)
    ev_class = classify_eigenvalues(eigenvalues_sym)
 
    # ── Diagonalizable? ─────────────────────────────────────────────────────
    diag_flag = is_diagonizable(A, eigenvalues_sym)
 
    if diag_flag:
        P, D_or_J, P_inv = diagonalize_matrix(A, eigenvalues_sym)
    else:
        P, D_or_J, P_inv = jordan_form(A, eigenvalues_sym)
 
    # ── Solution callable ───────────────────────────────────────────────────
    x_of_t = build_solution(A, x0, diag_flag, P, D_or_J, P_inv)
 
    # ── Stability ───────────────────────────────────────────────────────────
    stability_info = stability_analysis(ev_class['all'])
 
    # ── Symbolic solution string ─────────────────────────────────────────────
    sol_str = format_solution_string(eigenvalues_sym, P, n, diag_flag)
 
    # ── Full terminal report ─────────────────────────────────────────────────
    full_report(A, x0, eigenvalues_sym, ev_class,
                char_poly, lam_sym,
                diag_flag, P, D_or_J, P_inv,
                stability_info, sol_str, t0, tf)
 
    # ── Phase portrait ───────────────────────────────────────────────────────
    out_img = "phase_portrait.png"
    plot_phase_portrait(A, x0,t0,tf,x_of_t,
                        stability_info, ev_class["all"], out_img)
 
    print("\n  ✔  Done.  Plot written to:", out_img)
    print("═" * 62 + "\n")
 
 
if __name__ == "__main__":

    main()
 