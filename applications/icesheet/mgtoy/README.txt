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
