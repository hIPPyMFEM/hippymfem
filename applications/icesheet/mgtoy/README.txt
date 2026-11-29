Toy models (2026-11-24) for "can the icesheet solver's iteration counts be made resolution independent?"
Run with ~/envs/hippymfem-jax011/bin/python; the *.out files hold the results.
- scalar.py:  scalar velocity-block analogue on a slab. The current two-level (lines + depth collapse) method grows as H/h
              once the node spacing h < thickness H; horizontal coarsening with lines on every level stays flat.
- stokes.py:  2D x-z Stokes, Q2-Q1, periodic, friction beta, w = 0 at the bed. Compares:
              the current preconditioner; an exact velocity solve with the lines' Schur complement;
              velocity multigrid; the eigenvalues of S_D^-1 S.
- stokes2.py: coupled V-cycle smoothers (block lower-triangular vs Braess-Sarazin type, V(1,1) vs V(2,2)).
- stokes3.py: the current preconditioner against coupled V(2,2), by number of layers.
- stokes4.py: exact or 5-column pressure patches in the smoother.
- stokes5.py: full coarsening (x and z halved, as MFEM refinement).
- stokes6.py: + the smoother's Schur complement solved by k CG steps (additive Schwarz, 5-column patches).
Result (8 layers, beta 1, GMRES to 1e-8, h/H = 1, 1/2, 1/4, 1/8, 1/16):
  current 20, 30, 69, 178, -;  coupled V(2,2) with 3 inner CG steps 9, 10, 10, 10, 12.
- rough.py (+ rough_run.py, rough_coarse.py, rough_fix.py), 2026-11-25: the production two-level method (lumped
              node-normal penalty, straight-sided cells on a sampled bed, BS smoother with inner GMRES(3) on
              3-column patches, bed-frame collapsed space, coarse level on the fine vertices, normal dropped at the
              bed) over flat, random and zigzag beds.  Results in rough_results.txt: roughness is not the cause;
              the coarse level's current preconditioner applied once grows the coarse residual on slippery beds;
              more levels (current method only on the coarsest, h/H >= 1/2) restore near-flat counts.
- nexus_build_pymfem_cuda_mixedint.sh (+ nexus_thrust_compat.h, nexus_verify_pymfem_cuda.py), 2026-11-26: the Nexus
              build of PyMFEM with MFEM and hypre on CUDA 13 (sm_120) and 64-bit hypre indices, as run there (it sources
              ~/hippymfem_nexus/env.sh).  hypre 2.32 needs C++17 and the Thrust functions that CUDA 13 dropped
              (nexus_thrust_compat.h).  The test driver's base3gpu and mg3l44gpu runs use it (HM_CUDAHYPRE=1
              HIPPYMFEM_HYPRE_DEVICE=1).  At 2 km on 8 cards hypre on the cards took the same or fewer iterations as on
              the host and the collapsed AMG 0.15 s an iteration instead of 0.75: mg3l44 7/10/14 iterations to
              1e-6/1e-7/1e-8 at 7.5 s each (host AMG 8/11/16 at 8.5 s).
- 2026-11-28, hypre on the cards at 1 km (32 GPUs, three levels): MFEM's device defaults on the collapsed problem (PMIS,
              l1-Jacobi) took 77 iterations to 1e-6 (host AMG 11).  Chebyshev with two sweeps, now the default with
              hypre on the cards (matrixfree._collapsed; HM_COLLAPSED_AMG overrides it): 9/12/15 iterations to
              1e-6/1e-7/1e-8 and 40 on the velocity probe (host 11/14/17 and 45), 7.63 s an iteration (host 8.72); as
              the host at 10 and 2 km.  mfem.ParAdd on the device leaves the bed frame's rows sorted by column, not
              with the diagonal first (484,423 of 1,635,069 rows at 10 km): from hypre 3.1 the device multipass
              interpolation of the aggressive levels reads a row's first entry as its diagonal (found on Lux; hypre
              2.32 interpolates with type 7 there and is unaffected).  matrixfree._bed_frame applies I^T (A + E) I
              with hypre on the cards (HM_DIAG_FIRST_FIX=0 leaves it out; HM_CHECK_DIAG_FIRST=<prefix> counts the
              rows).  nexus_bt_check.py: fast_Bt's product, now without the copy of B_e^T (4.4 GB a rank at 1 km)
              that ran a rank out of memory.  nexus_mg_test.sh: MG_OUT, and cmds/mg_runs.<job id> for a queued job.
