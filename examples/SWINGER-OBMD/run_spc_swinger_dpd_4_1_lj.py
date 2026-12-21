#!/usr/bin/env python3
"""
SWINGER/DPD AdResS run (periodic) in LJ units with iterative TD force; resumes from last
finished iter_NNN. Parameters are given in real units and converted to LJ (SPC O basis).

OUT_DIR/
  start_lj.data, td_force_start.dat   LJ-unit copies of DATA_FILE, TD_START
  preequil/   nvt + viscous run from DATA_FILE (if PREEQUIL)
  iter_NNN/   in.lammps log.txt restart.bin nden_profile.out temp_profile.out
              pxx_profile.out (sum of per-atom -P_xx*V per bin) td_force.dat (from iter_001, built from previous nden_profile.out)
All LAMMPS files are in LJ units; thermo column v_TK is T in K.
"""

import math
import os
import subprocess
import sys
import numpy as np
from scipy.interpolate import UnivariateSpline

# -- LAMMPS ----------------------------------------------------------------
LAMMPS_BIN = os.path.abspath("../../build/lmp")
N_MPI      = 2

# -- Starting configuration (real units) ----------------------------------
DATA_FILE = os.path.abspath("spc_dpd_4_1_equil.data")  # start configuration
PREEQUIL  = False                  # nvt + viscous pre-equil first (needed for AT-only config)
TD_START  = "td_force_dpd_4_1.dat" # TD force for iter_000; None = zero

# -- LJ unit basis (SPC O) and real-unit constants ------------------------
sigma_u = 3.166          # length (A)
eps_u   = 0.1553         # energy (kcal/mol)
mass_u  = 15.9994        # mass (g/mol)
kB      = 0.0019872067   # Boltzmann constant (kcal/mol/K)
qqrd2e  = 332.06371      # Coulomb constant (kcal*A/(mol*e^2))
ftm2v   = 48.88821291    # sqrt((kcal/mol)/(g/mol)) in A/fs
tau_u   = sigma_u * math.sqrt(mass_u / eps_u) * ftm2v   # time (fs)

# -- Box (A) ---------------------------------------------------------------
Lx, Ly, Lz = 112.096, 28.024, 28.024

# -- Pair style ------------------------------------------------------------
rc_AT      = 9.0     # AT pair cutoff (A)
epsilon_rf = 80.0    # reaction-field dielectric constant
eps_OO     = 0.1553  # SPC O-O LJ epsilon (kcal/mol)
sig_OO     = 3.166   # SPC O-O LJ sigma (A)
cap_OO     = 1.70    # O-O LJ+Coulomb force-cap radius (A)
cap_OH     = 0.80    # O-H Coulomb force-cap radius (A)
cap_HH     = 1.40    # H-H Coulomb force-cap radius (A)

# -- Bond / angle ----------------------------------------------------------
k_OH      = 1000.0   # O-H bond spring constant (kcal/mol/A^2), SHAKE-constrained
r_OH      = 1.0      # O-H equilibrium bond length (A)
k_HOH     = 500.0    # H-O-H angle spring constant (kcal/mol/rad^2), SHAKE-constrained
theta_HOH = 109.47   # H-O-H equilibrium angle (degrees)

# -- AdResS zones (distances from center, A) -------------------------------
x_ATc  = Lx / 2.0    # box center = AT zone center (A)
x_ATwB = 10.0        # AT/ATwB boundary: bundling springs activate here
x_HY   = 16.0        # ATwB/HY boundary: force interpolation (w ramp) starts here
x_CG   = 25.0        # HY/CG boundary: beyond this w=0, pure CG forces

# -- SWINGER ---------------------------------------------------------------
nmap      = 4        # molecules per bundle
rskin     = 4.0      # bundling skin (A)
kspring   = 2.39     # bundling spring constant (kcal/mol/A^2), F=kspring*(r-r0)
r0_sw     = 3.0      # bundling spring rest length (A)
rmax_sw   = 12.0     # bundling spring off beyond this (A)
bcut1     = 3.9      # greedy bundling cutoff, members 2-4 (A)
bcut2     = 5.5      # greedy bundling cutoff, members 5+ (A)
oxy_type  = 1        # atom type of the SPC oxygen
seed_sw   = 7459     # RNG seed

# -- DPD CG parameters ----------------------------------------------------
# scaled from Nmap=8 (Groot-Warren: rc ~ N^(1/3), a ~ N)
a_dpd     = 3.6479   # BCG-BCG conservative repulsion strength (kcal/mol/A)
rc_dpd    = 7.1491   # BCG-BCG conservative-force cutoff (A)
cut_dpd   = 7.1417   # BCG-BCG dissipative/random-force cutoff (A)
gamma_dpd = 200.97   # BCG-BCG dissipative friction (kcal*fs/(mol*A^2))
T_dpd     = 298.0    # temperature for random force amplitude (K)

gamma_at  = 2.3901   # AT-level DPD friction (kcal*fs/(mol*A^2))
rc_at_dpd = 13.0     # AT-level DPD cutoff (A)

gamma_dpd_preequil = gamma_dpd  # != gamma_dpd gives a noise jump at iter_000
preequil_steps     = 5000   # pre-equil steps
preequil_gamma_viscous = 3.0  # pre-equil fix viscous drag (g/mol/fs)

# -- Thermostat -----------------------------------------------------------
# "pddpd": fix nve + AT-level DPD on all pairs; "nvt": Nose-Hoover + AT-level DPD in bundles
thermostat = "pddpd"
T_target = 298.0     # thermostat target temperature (K)
nvt_tau  = 100.0     # Nose-Hoover coupling time (fs)

# -- Run parameters --------------------------------------------------------
total_steps  = 1000000 # total simulation steps
tdf_interval = 50000   # steps per TD force update
dt           = 1.0     # timestep (fs)
neigh_skin   = 4.0     # neighbor skin (A)
thermo_out   = 100     # thermo output interval
profile_out  = 100     # profile output interval
nden_bin     = 1.0     # nden_profile.out bin width (A)
tprof_bin    = 2.0     # temp_profile.out bin width (A)

# -- TD force -------------------------------------------------------------
# F_new = F_old - C_td * dNDP/dx on (td_x_start, td_x_end)
C_td        = 6.0    # update strength (kcal/mol)
n_td_points = 1000   # td_force.dat points
td_smooth_s = 0.3    # NDP spline smoothing
td_x_start  = x_HY - 4.0
td_x_end    = x_CG + 4.0

# -- Output root -----------------------------------------------------------
OUT_DIR = "adress_run_dpd_4_1_lj"


# -- real -> LJ ------------------------------------------------------------

def L(x):    return x / sigma_u                           # length
def E(e):    return e / eps_u                             # energy
def F(f):    return f * sigma_u / eps_u                   # force
def K(k):    return k * sigma_u**2 / eps_u                # spring constant
def G(g):    return g * sigma_u**2 / (eps_u * tau_u)      # DPD friction
def T(t):    return kB * t / eps_u                        # temperature
def TM(t):   return t / tau_u                             # time
def M(m):    return m / mass_u                            # mass
def V(v):    return v * tau_u / sigma_u                   # velocity
def Q(q):    return q * math.sqrt(qqrd2e / (sigma_u * eps_u))  # charge
def GV(g):   return g * tau_u / mass_u                    # viscous drag


def convert_data(src, dst):
    """real-unit LAMMPS data file (atom_style full) -> LJ"""
    with open(src) as f:
        lines = f.read().splitlines()
    sections = {"Masses", "Atoms", "Velocities", "Bonds", "Angles"}
    out, sec = [], None
    for ln in lines:
        w = ln.split()
        if w and w[0] in sections:
            sec = w[0]
            out.append(ln)
            continue
        if not w or sec in ("Bonds", "Angles"):
            out.append(ln)
            continue
        if sec is None:
            if len(w) == 4 and w[2].endswith("lo"):
                ln = f"{L(float(w[0])):.12g} {L(float(w[1])):.12g} {w[2]} {w[3]}"
            elif "units = real" in ln:
                ln = ln.replace("units = real", "units = lj")
        elif sec == "Masses":
            ln = f"{w[0]} {M(float(w[1])):.12g}"
        elif sec == "Atoms":
            ln = " ".join(w[:3] + [f"{Q(float(w[3])):.12g}"]
                          + [f"{L(float(x)):.16g}" for x in w[4:7]] + w[7:])
        elif sec == "Velocities":
            ln = " ".join([w[0]] + [f"{V(float(x)):.16g}" for x in w[1:4]])
        out.append(ln)
    with open(dst, "w") as f:
        f.write("\n".join(out) + "\n")


def read_td_force(path):
    """LJ td_force.dat -> (x A, F kcal/mol/A)"""
    x, f = np.loadtxt(path, unpack=True)
    return x * sigma_u, f * eps_u / sigma_u


def write_td_force(x_tab, F_tab, path):
    """real (x A, F kcal/mol/A) -> LJ td_force.dat"""
    with open(path, "w") as f:
        for xi, fi in zip(x_tab, F_tab):
            f.write(f"{L(xi):.8g} {F(fi):.8g}\n")


# -------------------------------------------------------------------------

def _sw_fix(td_force_file=None, gamma=None, preequil=False):
    g = gamma_dpd if gamma is None else gamma
    lines = [
        f"fix             sw all swinger {nmap} {L(x_ATc):.8g} {L(x_ATwB):.8g} "
        f"{L(x_HY):.8g} {L(x_CG):.8g} &",
        f"                rskin {L(rskin):.8g} kspring {K(kspring):.8g} r0 {L(r0_sw):.8g} "
        f"rmax {L(rmax_sw):.8g} bcut1 {L(bcut1):.8g} bcut2 {L(bcut2):.8g} &",
        f"                oxygen_type {oxy_type} seed {seed_sw} bundles bundle &",
        f"                a_dpd {F(a_dpd):.8g} gamma_dpd {G(g):.8g} T_dpd {T(T_dpd):.8g} "
        f"rc_dpd {L(rc_dpd):.8g} &",
        f"                cut_dpd {L(cut_dpd):.8g} gamma_at {G(gamma_at):.8g} "
        f"rc_at_dpd {L(rc_at_dpd):.8g}",
    ]
    if thermostat == "pddpd" and not preequil:
        lines[-1] += " at_dpd all"
    if td_force_file:
        lines[-1] += " &"
        lines.append(f"                tdforce {os.path.abspath(td_force_file)}")
    return "\n".join(lines)


def _styles_block():
    return f"""\
pair_style      spc {L(rc_AT):.8g} {epsilon_rf}
bond_style      harmonic
angle_style     harmonic
special_bonds   lj/coul 0.0 0.0 0.0
"""


def _integrator_block():
    if thermostat == "pddpd":
        return "velocity        all zero linear\nfix             1 all nve"
    if thermostat == "nvt":
        return f"fix             1 all nvt temp {T(T_target):.8g} {T(T_target):.8g} {TM(nvt_tau):.8g}"
    sys.exit(f"ERROR: unknown thermostat '{thermostat}'")


def _pair_bond_block():
    return f"""\
pair_coeff      1 1 {E(eps_OO):.8g} {L(sig_OO):.8g} {L(rc_AT):.8g} {L(cap_OO):.8g}
pair_coeff      1 2 0.0 1.0 {L(rc_AT):.8g} {L(cap_OH):.8g}
pair_coeff      2 2 0.0 1.0 {L(rc_AT):.8g} {L(cap_HH):.8g}

bond_coeff      1 {K(k_OH):.8g} {L(r_OH):.8g}

angle_coeff     1 {E(k_HOH):.8g} {theta_HOH}

neighbor        {L(neigh_skin):.8g} bin
neigh_modify    delay 0 every 1

timestep        {TM(dt):.8g}
"""


def _thermo_block():
    return f"""\
variable        TK equal temp*{eps_u / kB:.10g}
thermo          {thermo_out}
thermo_style    custom step time etotal pe ke temp press pxx v_TK
"""


def _coeff_fix_block(td_force_file=None, gamma=None):
    return f"""\
{_pair_bond_block()}
{_sw_fix(td_force_file, gamma=gamma)}
fix             shake all shake 1e-4 20 0 b 1 a 1
{_integrator_block()}

group           oxygen type 1
compute         ndenprof oxygen chunk/atom bin/1d x lower {L(nden_bin):.8g} units box
fix             2 oxygen ave/chunk {profile_out} 1 {profile_out} ndenprof density/number &
                file nden_profile.out
compute         tprofc all chunk/atom bin/1d x lower {L(tprof_bin):.8g} units box
fix             3 all ave/chunk {profile_out} 1 {profile_out} tprofc temp adof 2.0 &
                file temp_profile.out
compute         sa all stress/atom NULL
fix             4 all ave/chunk {profile_out} 1 {profile_out} tprofc c_sa[1] norm none &
                file pxx_profile.out

{_thermo_block()}"""


def _read_block(start_file):
    if start_file.endswith(".data"):
        return f"""\
units           lj
boundary        p p p
atom_style      full
fix             Bundles all property/atom d_bundle
{_styles_block()}
read_data       {os.path.abspath(start_file)} nocoeff fix Bundles NULL Bundles
"""
    return f"""\
read_restart    {os.path.abspath(start_file)}
fix             Bundles all property/atom d_bundle
{_styles_block()}"""


def write_input_itern(iter_dir, start_file, td_force_file):
    content = f"""\
{_read_block(start_file)}
comm_modify     vel yes
newton          on

{_coeff_fix_block(td_force_file=td_force_file)}
run             {tdf_interval}
write_restart   restart.bin
"""
    path = os.path.join(iter_dir, "in.lammps")
    with open(path, "w") as f:
        f.write(content)
    return path


def write_input_preequil(preequil_dir, data_file):
    content = f"""\
{_read_block(data_file)}
comm_modify     vel yes
newton          on

{_pair_bond_block()}
{_sw_fix(gamma=gamma_dpd_preequil, preequil=True)}
fix             visc all viscous {GV(preequil_gamma_viscous):.8g}
fix             shake all shake 1e-4 20 0 b 1 a 1
fix             1 all nvt temp {T(T_target):.8g} {T(T_target):.8g} {TM(nvt_tau):.8g}

{_thermo_block()}
run             {preequil_steps}
write_restart   restart.bin
"""
    path = os.path.join(preequil_dir, "in.lammps")
    with open(path, "w") as f:
        f.write(content)
    return path


def run_lammps(in_file, work_dir):
    lmp_args = ["-in", in_file, "-screen", "none", "-log", "log.txt"]
    if N_MPI > 1:
        cmd = ["mpirun", "-np", str(N_MPI), LAMMPS_BIN] + lmp_args
    else:
        cmd = [LAMMPS_BIN] + lmp_args
    print(f"  cmd: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=work_dir)
    if result.returncode != 0:
        sys.exit(f"LAMMPS failed (exit {result.returncode}) in {work_dir}")
    if N_MPI > 1:
        _print_log(os.path.join(work_dir, "log.txt"))


def _print_log(log_file):
    try:
        with open(log_file) as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"  (log file not found: {log_file})")
        return

    in_thermo = False
    for line in lines:
        s = line.strip()
        if s.startswith("WARNING:"):
            print(f"  {s}")
        elif s.startswith("Step "):
            in_thermo = True
            print(f"  {s}")
        elif in_thermo:
            if s.startswith("Loop time"):
                print(f"  {s}")
                in_thermo = False
            elif s:
                print(f"  {s}")


def read_density_profile(profile_file):
    """fix ave/chunk file -> (bin centers A, time-averaged density)"""
    x_list   = []
    rho_list = []

    with open(profile_file) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        parts = line.split()
        if len(parts) == 3:   # block header
            try:
                n_chunks = int(parts[1])
            except ValueError:
                i += 1
                continue
            x_blk, rho_blk = [], []
            for _ in range(n_chunks):
                i += 1
                row = lines[i].split()
                x_blk.append(float(row[1]))
                rho_blk.append(float(row[3]))
            x_list.append(x_blk)
            rho_list.append(rho_blk)
        i += 1

    if not x_list:
        sys.exit(f"No data in {profile_file}")

    x_abs   = np.array(x_list[0]) * sigma_u
    rho_avg = np.mean(np.array(rho_list), axis=0)
    return x_abs, rho_avg


def compute_ndp(x_abs, rho_avg):
    """fold about x_ATc, normalize to AT density"""
    X_dist = np.abs(x_abs - x_ATc)

    X_rounded = np.round(X_dist * 2) / 2
    X_unique  = np.unique(X_rounded)
    rho_folded = np.array([rho_avg[X_rounded == xu].mean() for xu in X_unique])

    at_mask  = X_unique < x_ATwB
    if not np.any(at_mask):
        sys.exit("No bins in AT zone - check x_ATwB")
    rho_ref  = rho_folded[at_mask].mean()

    NDP = rho_folded / rho_ref
    return X_unique, NDP


def compute_td_force(X_dist, NDP, prev_td_file=None):
    x_tab = np.linspace(0.0, td_x_end, n_td_points)

    spl  = UnivariateSpline(X_dist, NDP, k=3, s=td_smooth_s, ext=3)
    dNDP = spl.derivative()(x_tab)

    if prev_td_file and os.path.exists(prev_td_file):
        px, pf = read_td_force(prev_td_file)
        prev_f = np.interp(x_tab, px, pf)
    else:
        prev_f = np.zeros(n_td_points)

    td_mask       = (x_tab > td_x_start) & (x_tab < td_x_end)
    F_tab         = np.zeros(n_td_points)
    F_tab[td_mask] = prev_f[td_mask] - C_td * dNDP[td_mask]

    return x_tab, F_tab


def find_resume_point():
    """-> (next iter, last restart, last td_force.dat); (0, None, None) if fresh"""
    if not os.path.isdir(OUT_DIR):
        return 0, None, None

    completed = []
    i = 0
    while True:
        iter_dir = os.path.join(OUT_DIR, f"iter_{i:03d}")
        restart  = os.path.join(iter_dir, "restart.bin")
        if not os.path.isdir(iter_dir):
            break
        if os.path.isfile(restart):
            completed.append(i)
        i += 1

    if not completed:
        return 0, None, None

    last = completed[-1]
    prev_restart = os.path.join(OUT_DIR, f"iter_{last:03d}", "restart.bin")
    td_file      = os.path.join(OUT_DIR, f"iter_{last:03d}", "td_force.dat")
    prev_td_file = td_file if os.path.isfile(td_file) else None
    return last + 1, prev_restart, prev_td_file


def main():
    print("SWINGER/DPD AdResS simulation (4-to-1 mapping, LJ units)")
    print(f"OUT_DIR: {os.path.abspath(OUT_DIR)}")
    print(f"LJ basis: sigma {sigma_u} A, eps {eps_u} kcal/mol, m {mass_u} g/mol, "
          f"tau {tau_u:.4f} fs")
    total_iters = total_steps // tdf_interval
    if total_steps % tdf_interval != 0:
        print(f"WARNING: total_steps={total_steps} not divisible by "
              f"tdf_interval={tdf_interval}; last {total_steps % tdf_interval} steps skipped")
    if total_iters == 0:
        sys.exit("ERROR: total_steps < tdf_interval, nothing to run")

    os.makedirs(OUT_DIR, exist_ok=True)

    data_lj = os.path.abspath(os.path.join(OUT_DIR, "start_lj.data"))
    if not os.path.isfile(data_lj):
        convert_data(DATA_FILE, data_lj)
    td_start_lj = None
    if TD_START:
        td_start_lj = os.path.abspath(os.path.join(OUT_DIR, "td_force_start.dat"))
        if not os.path.isfile(td_start_lj):
            x, f = np.loadtxt(TD_START, unpack=True)
            write_td_force(x, f, td_start_lj)

    preequil_dir = os.path.join(OUT_DIR, "preequil")
    start_file   = os.path.join(preequil_dir, "restart.bin") if PREEQUIL else data_lj
    if PREEQUIL and not os.path.isfile(start_file):
        print("-- pre-equilibration ---------------------------------------")
        os.makedirs(preequil_dir, exist_ok=True)
        in_path = write_input_preequil(preequil_dir, data_lj)
        run_lammps(os.path.basename(in_path), preequil_dir)
    else:
        print(f"  start: {start_file}")

    start_i, prev_restart, prev_td_file = find_resume_point()
    if start_i == 0:
        prev_restart = start_file
    end_i = total_iters

    if start_i >= end_i:
        sys.exit(f"Already complete: {start_i} of {total_iters} iterations done, nothing to run")

    if start_i == 0:
        print(f"AdResS iterative run (DPD): {total_steps} steps, TDF every {tdf_interval} steps "
              f"({total_iters} iters), C_td={C_td} kcal/mol")
    else:
        print(f"{'='*60}")
        print(f"RESUMING from iter_{start_i:03d}  "
              f"(iter_{start_i-1:03d}/restart.bin found)")
        print(f"  running:  iter_{start_i:03d} .. iter_{end_i-1:03d}  ({end_i-start_i} iters "
              f"of {total_iters} total)")
        print(f"{'='*60}")

    for i in range(start_i, end_i):
        iter_dir = os.path.join(OUT_DIR, f"iter_{i:03d}")
        os.makedirs(iter_dir, exist_ok=True)
        print(f"\n-- iteration {i:03d} -----------------------------------------")

        td_file = td_start_lj if i == 0 else None
        if i > 0:
            td_file      = os.path.join(iter_dir, "td_force.dat")
            prev_profile = os.path.join(OUT_DIR, f"iter_{i-1:03d}", "nden_profile.out")
            x_abs, rho   = read_density_profile(prev_profile)
            X_dist, NDP  = compute_ndp(x_abs, rho)
            x_td, F_td   = compute_td_force(X_dist, NDP, prev_td_file)
            write_td_force(x_td, F_td, td_file)
            print(f"  TD force: max|F|={np.max(np.abs(F_td)):.4f} kcal/mol/A  -> {td_file}")

        in_path = write_input_itern(iter_dir, prev_restart, td_file)

        run_lammps(os.path.basename(in_path), iter_dir)

        prev_restart = os.path.join(iter_dir, "restart.bin")
        prev_td_file = td_file

    print(f"\nDone. Final restart: {prev_restart}")


if __name__ == "__main__":
    main()
