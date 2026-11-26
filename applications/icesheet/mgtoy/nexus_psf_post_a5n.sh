# Positive point spread functions (applications/marmousi/psf.py's H~ = W a S S^T a W) against the low rank for the
# misfit Hessian of the 5 km node-normal inversion at its Laplace point (real_a5n's Gauss-Newton iterate 8), as
# posteriors: linearized prediction variances against the true Hessian's, and as preconditioners of H + R with the
# true H (applications/icesheet/psf_posterior.py). The combs and test products are hessian_compare's
# (out/real_a5n_psf/compare); the low rank is the Laplace approximation's basis (out/real_a5n_gn8/lowrank).
# The options are the run's (args.json must match; --eps-strain 1e-5 is its floor). One GPU.
export ICESHEET_FACE_DOFS=${ICESHEET_FACE_DOFS:-1}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
time python psf_posterior.py out/real_a5n_psf out/real_a5n_psf/${PP_DEST:-pospsf} out/real_a5n_psf/compare \
    out/real_a5n_gn8/lowrank out/real_a5n_gn8 \
    --grid bedmap3 --cell 5 --adapt 3 --nz 1 --data observed --shelf-rheology invert --init from:out/real_a5c50o20c25_gn15 \
    --prior matern --prior-std 2 --prior-corr 25 --noise-floor 5 --obs-spacing 20 --max-newton 60 --g-ref 2656 \
    --penalty lumped --penalty-normals node --friction-cap 1e6 --eps-strain 1e-5 \
    --factors ${FACTORS:-double} --jacobian ${JACOBIAN:-galerkin} --time-limit ${TL:-30000}
