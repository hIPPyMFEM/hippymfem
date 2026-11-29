# The coupled two-grid V-cycle (scale.py --multigrid 2, multilevel.TwoLevelStokes; 2026-11-24 prototype) against the
# current preconditioner, on a mesh refined once from its grid (the coarse level is the grid's own mesh).
# scale.py --measure at the shallow-ice state with the range probe (b = J x*, x* = 0.1 u): a solve to 1e-6, its
# Krylov count and its error against x*.  Plain FGMRES(50), no deflation, for both.
# MG_STAGES: "smoke" (20 -> 10 km cells on 2 ranks, the default options), "a8" (8 -> 4 km cells, 8 ranks), "a4"
# (4 -> 2 km cells, 8 ranks, JAX MG_JAX, 0.4 there by default); a "v" after the name (a8v, a4v): the velocity probe
# (b = 0.1 u) instead; "a16" (16 -> 8 km) and "a2" (2 -> 1 km, MG_N ranks, 32 by default) as well; with
# HM_MEASURE_VELOCITY=1 a range-probe run solves the velocity case too, from the same set-up.  MG_N (a8, a2): ranks;
# MG_PER: ranks a node (8; 32 puts four on a card); MG_DUMP: a folder for HM_DUMP_ERROR, one subfolder a run.  MG_RUNS: names of the runs of the a stages (base mg mgc10 mgi3 ...).
S=${MG_OUT:-out/mg_test}; mkdir -p $S     # MG_OUT: another folder, for runs whose names out/mg_test already has
# hypre_omp (below) has 64-bit global indices: only the mixedint PyMFEM matches it (submit with HM_MIXEDINT=1; without
# it the spaces' vectors crash in hypre once the global sizes pass a rank's 32-bit view, seen at --refine 2, 2026-11-25)
case "$HM_ENV" in *mixedint*) ;; *) echo "mg_test.sh: submit with HM_MIXEDINT=1 (HM_ENV is $HM_ENV)"; exit 1 ;; esac
# the threaded host hypre, except with HM_CUDAHYPRE=1, whose own hypre runs on the cards
[ "${HM_CUDAHYPRE:-0}" = 1 ] || export LD_LIBRARY_PATH=$HOME/hippymfem_nexus/hypre_omp/lib64:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=passive
export HIPPYMFEM_GPU_MEM_FRACTION=${MG_JAX:-0.30} NUMPY_MADVISE_HUGEPAGE=0
COMMON="--grid bedmap3 --solver columns --forcing --coarse amg --coarse-frame bed --coarse-krylov none --coarse-maxit 2 --restart 50 --deflate 0 --penalty lumped --penalty-normals node --friction-from out/cala5n3 --eps-strain 1e-3 --no-derivatives --measure --krylov-count --krylov-its 1 --repeats 1 --probe range --rtol 1e-6"
opts() {
  case $1 in
    base) echo "--multigrid 0" ;;
    mg) echo "--multigrid 2" ;;
    mgc10) echo "--multigrid 2 --mg-coarse-its 10" ;;
    mgi3) echo "--multigrid 2 --mg-inner 3" ;;
    mgc10i3) echo "--multigrid 2 --mg-coarse-its 10 --mg-inner 3" ;;
    mg1) echo "--multigrid 2 --mg-sweeps 1" ;;
    mgp) echo "--multigrid 2 --mg-project 1" ;;
    mgnp) echo "--multigrid 2 --mg-project 0" ;;
    mgs) echo "--multigrid 2 --mg-coarse-its -1" ;;
    mgpc10) echo "--multigrid 2 --mg-project 1 --mg-coarse-its 10" ;;
    mgo) echo "--multigrid 2 --mg-geometry own" ;;
    mgg) echo "--multigrid 2 --mg-geometry fine" ;;
    mggs08) echo "--multigrid 2 --mg-geometry fine --mg-scale 0.8" ;;
    mggc10) echo "--multigrid 2 --mg-geometry fine --mg-coarse-its 10" ;;
    mgg3) echo "--multigrid 2 --mg-geometry fine --mg-sweeps 3" ;;
    baseT) echo "--multigrid 0" ;;
    mggT) echo "--multigrid 2 --mg-geometry fine" ;;
    mggc10T) echo "--multigrid 2 --mg-geometry fine --mg-coarse-its 10" ;;
    mggi3) echo "--multigrid 2 --mg-geometry fine --mg-inner 3" ;;
    mggi3T) echo "--multigrid 2 --mg-geometry fine --mg-inner 3" ;;
    mggs08T) echo "--multigrid 2 --mg-geometry fine --mg-scale 0.8" ;;
    mggs06T) echo "--multigrid 2 --mg-geometry fine --mg-scale 0.6" ;;
    mggs08i2T) echo "--multigrid 2 --mg-geometry fine --mg-scale 0.8 --mg-inner 2" ;;
    mggal) echo "--multigrid 2 --mg-geometry fine --mg-galerkin 1" ;;
    mggals08) echo "--multigrid 2 --mg-geometry fine --mg-galerkin 1 --mg-scale 0.8" ;;
    mgsv) echo "--multigrid 2 --mg-coarse-its -1 --mg-scale 0.8" ;;
    mggcol) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1" ;;
    mggcols08) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.8" ;;
    mggcols08T) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.8" ;;
    mggcols06) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.6" ;;
    mggcols07) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7" ;;
    mggcols09) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.9" ;;
    mggcols08v1) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.8 --mg-sweeps 1" ;;
    mggcols08r20) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.8 --restart 20" ;;
    baser20) echo "--multigrid 0 --restart 20" ;;
    mggcols08i3) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.8 --mg-inner 3" ;;
    mggcols06b) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.6" ;;
    mggcols08i3T|mggcols08i3v) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.8 --mg-inner 3" ;;
    mggcols07i3|mggcols07i3T|mggcols07i3d|mggcols07i3n32) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mggcols05i3d|mggcols05i3|mggcols05i3r) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3" ;;
    mggcols05i3m) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-mask-floating 1" ;;
    mggcols05i3h) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-held 3,0" ;;
    mggcols05i3hm) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-held 3,0 --mg-mask-floating 1" ;;
    mggcols07i3h) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3 --mg-held 3,0" ;;
    mggcols05i3g4) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-mask-gz 4" ;;
    mggcols05i3lf) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-line-fix 1" ;;
    mggcols05i3cp0) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-coarse-pressure 0" ;;
    mggcols05i3gal4) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-galerkin 1 --mg-coarse-its 4" ;;
    mggcols05i3s) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.5 --mg-inner 3 --mg-coarse-its -1" ;;
    based|basen32|base3) echo "--multigrid 0" ;;
    # 2026-11-25 three levels (--mg-levels 3) against two on the same mesh (--refine 2: the two-level run's coarse level is
    # the middle mesh)
    mg2l) echo "--multigrid 2 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3l) echo "--multigrid 2 --mg-levels 3 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3lc4) echo "--multigrid 2 --mg-levels 3 --mg-coarsest-its 4 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3lc10) echo "--multigrid 2 --mg-levels 3 --mg-coarsest-its 10 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3lm4) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 0 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg2lc4) echo "--multigrid 2 --mg-coarse-its 4 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    # 2026-11-26 the 1 km plateau: mg3lm4 with dumps (d), the coarsest solved by FGMRES(4) too (c4), 8 middle steps (m8)
    mg3lm4d) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 0 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3lm4c4) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 4 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3lm8) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 8 --mg-coarsest-its 0 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    # with deflated restarting (flexible GCRO-DR, production's default --deflate 4; COMMON has 0)
    mg3lm4f4) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 0 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3 --deflate 4" ;;
    mg3lm4f8) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 0 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3 --deflate 8" ;;
    base3f4) echo "--multigrid 0 --deflate 4" ;;
    # the coarsest solved by FGMRES(4) as well (13298: the 1 km plateau gone, 14 its to 1e-7), without and with deflation
    mg3l44) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 4 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
    mg3l44f4) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 4 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3 --deflate 4" ;;
    # 2026-11-26 hypre on the cards (submit with HM_CUDAHYPRE=1 HIPPYMFEM_HYPRE_DEVICE=1): the same runs, new names
    base3gpu) echo "--multigrid 0" ;;
    mg3l44gpu) echo "--multigrid 2 --mg-levels 3 --mg-coarse-its 4 --mg-coarsest-its 4 --mg-geometry fine --mg-collapsed 1 --mg-scale 0.7 --mg-inner 3" ;;
  esac
}
# 2026-11-27 the collapsed problem's BoomerAMG with hypre on the cards (MFEM's defaults there: PMIS, l1-Jacobi)
amgvar() {
  case $1 in
    "") echo "" ;;
    hmis) echo "coarsen=10" ;;
    cheb) echo "relax=16" ;;
    tsgs) echo "relax=11" ;;
    agg0) echo "agg=0" ;;
    hc) echo "coarsen=10,relax=16" ;;
    sw2) echo "sweeps=2" ;;
    ca) echo "relax=16,agg=0" ;;
    cs2) echo "relax=16,sweeps=2" ;;
    ci18) echo "relax=16,interp=18" ;;
    l1gs) echo "relax=8" ;;
    *) echo "mg_test.sh: unknown AMG variant $1" >&2; return 1 ;;
  esac
}
for STG in ${MG_STAGES:-smoke a8}; do
  case $STG in
    smoke) MESH="--cell 20 --nz 2 --refine 1 --fine-cell 10"; N=2; RUNS=${MG_SMOKE_RUNS:-mg base}; MIN=20 ;;
    a8|a8v) MESH="--cell 8 --nz 2 --refine 1 --fine-cell 4"; N=${MG_N:-8}; RUNS=${MG_RUNS:-base mg mgc10 mgi3}; MIN=30 ;;
    a4|a4v) MESH="--cell 4 --nz 2 --refine 1 --fine-cell 2"; N=8; RUNS=${MG_RUNS:-mg base}; MIN=${MG_MIN:-40}
            export HIPPYMFEM_GPU_MEM_FRACTION=${MG_JAX:-0.40} ;;
    # 16 -> 8 km cells, 8 ranks (the 16 km grid made here the first time: grids are named by twice the cell, k32)
    a16|a16v) MESH="--cell 16 --nz 2 --refine 1 --fine-cell 8"; N=8; RUNS=${MG_RUNS:-mg base}; MIN=${MG_MIN:-30}
              [ -f $ICESHEET_DATA/grid_bm3_k32.npz ] || python -c "import antarctica as an; print(an.Bedmap3Grid.load(32).summary())" ;;
    # 2 -> 1 km cells on MG_N ranks (32: as many columns a rank as a4 on 8, so the same memory and iteration time)
    a2|a2v) MESH="--cell 2 --nz 2 --refine 1 --fine-cell 1"; N=${MG_N:-32}; RUNS=${MG_RUNS:-mg base}; MIN=${MG_MIN:-80}
            export HIPPYMFEM_GPU_MEM_FRACTION=${MG_JAX:-0.40} ;;
    # three levels: the grid's mesh refined twice, 4 fine layers (as the stages above), 2 in the middle, 1 on the coarsest
    t40) MESH="--cell 40 --nz 1 --refine 2 --fine-cell 10"; N=${MG_N:-8}; RUNS=${MG_RUNS:-mg3l mg2l base3}; MIN=${MG_MIN:-20} ;;
    t8) MESH="--cell 8 --nz 1 --refine 2 --fine-cell 2"; N=${MG_N:-8}; RUNS=${MG_RUNS:-mg3lm4 mg2l base3 mg3l}; MIN=${MG_MIN:-50}
        export HIPPYMFEM_GPU_MEM_FRACTION=${MG_JAX:-0.40} ;;
    t4) MESH="--cell 4 --nz 1 --refine 2 --fine-cell 1"; N=${MG_N:-32}; RUNS=${MG_RUNS:-mg3lm4}; MIN=${MG_MIN:-80}
        export HIPPYMFEM_GPU_MEM_FRACTION=${MG_JAX:-0.40} ;;
  esac
  # a queued job's runs can be changed without losing its place: cmds/mg_runs.<job id> holds them
  RF=$HOME/hippymfem_nexus/cmds/mg_runs.${SLURM_JOB_ID:-none}
  [ -f "$RF" ] && RUNS=$(cat "$RF") && echo "mg_test.sh: runs from $RF: $RUNS"
  case $STG in *v) MESH="$MESH --probe velocity" ;; esac
  for R in $RUNS; do
    F=$S/${STG}_$R.json
    [ -f $F ] && grep -q '"solve"' $F && continue
    # a run named <run>_<variant>[_<variant>...]: <run>'s options with the collapsed problem's BoomerAMG changed
    # (amgvar) on every level, or with f<variant> on the finest level only (HM_COLLAPSED_AMG_FINE, applied after)
    B=${R%%_*}; AMGX=""; AMGF=""
    for P in $(echo "${R#$B}" | tr '_' ' '); do
      case $P in
        f?*) v=$(amgvar "${P#f}") || exit 1; AMGF=${AMGF:+$AMGF,}$v ;;
        *) v=$(amgvar "$P") || exit 1; AMGX=${AMGX:+$AMGX,}$v ;;
      esac
    done
    echo "=== $(date +%T) $STG $R: $(opts $B)${AMGX:+ HM_COLLAPSED_AMG=$AMGX}${AMGF:+ HM_COLLAPSED_AMG_FINE=$AMGF}"
    HM_COLLAPSED_AMG=$AMGX HM_COLLAPSED_AMG_FINE=$AMGF HM_DUMP_ERROR=${MG_DUMP:+$MG_DUMP/${STG}_$R} HM_DUMP_RESIDUAL=${MG_DUMP_RES:+$MG_DUMP_RES/${STG}_$R} SRUN_MIN=$MIN PER=${MG_PER:-8} launch $N python scale.py $COMMON ${MG_EXTRA:-} $MESH $(opts $B) --out $F
  done
done
python3 - <<'PY'
import json, glob, os
for f in sorted(glob.glob("out/mg_test/*.json")):
    r = json.load(open(f))
    s = r.get("solve", {})
    it = r.get("seconds", {}).get("iteration", {}).get("mean")
    print("%-28s its %4s  rel %-9s err %-9s  s/it %s" % (os.path.basename(f), s.get("iterations"), "%.2e" % s["residual"] if s else "-",
          "%.2e" % s["error"] if "error" in s else "-", "%.2f" % it if it else "-"))
    for t in r.get("solves", []):
        print("%-28s   to %.0e: its %4d  err %.2e (velocity %.2e)" % ("", t["rtol"], t["iterations"], t["error"], t["error_velocity"]))
    v = r.get("solve_velocity")
    if v:
        print("%-28s   velocity case: its %4d  rel %.2e" % ("", v["iterations"], v["residual"]))
    mg = (r.get("solver") or {}).get("multigrid") or {}
    for k in ("coarse_ratio", "middle_coarse_ratio"):
        if k in mg:
            q = mg[k]
            print("%-28s   %s (all, velocity, pressure rows): median %s max %s over %d" % ("", k, ["%.2f" % v for v in q["median"]],
                  ["%.2f" % v for v in q["max"]], q["n"]))
PY
