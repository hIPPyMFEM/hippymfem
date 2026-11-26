# The Antarctic ice sheet

The basal friction of the Antarctic ice sheet is inferred from the velocity of its
surface, with its uncertainty, and pushed through to a prediction of the ice it sends to
the ocean: the problem of T. Isaac, N. Petra, G. Stadler and O. Ghattas, *Scalable and
efficient algorithms for the propagation of uncertainty from data through inference to
prediction for large-scale problems, with application to flow of the Antarctic ice sheet*
(J. Comput. Phys. 296, 2015), with hIPPyMFEM on GPUs.

The ice is a viscous, incompressible, shear-thinning fluid (full Stokes with Glen's law);
the unknown is the log of the friction coefficient of a sliding law on its bed; the data
are the horizontal velocity of its surface; the predictions are the mass fluxes through
the margins that face the ocean.

What it shows about the library: a problem with two unknowns in two spaces (Taylor-Hood
velocity and pressure), which `PDEVariationalProblem` does not take, is written as one
residual density over six slots, and the library's kernels differentiate it into every
block the inverse problem needs, the Newton Jacobian of Glen's law included.  A class
glues the blocks and implements the library's `PDEProblem` interface; `Model`,
`ReducedSpaceNewtonCG`, `ReducedHessian`, `BiLaplacianPrior` and `GaussianLRPosterior`
then run unchanged.

![The synthetic problem at 20 km: the surface speed that is the data, the true friction, the MAP estimate and the posterior standard deviation](overview.png)

*The synthetic problem at 20 km (3.46 million unknowns, 31 172 parameters, one GPU): the
surface speed observed, the friction that made it, the friction inferred, and what is left
of the prior's uncertainty (with the low rank; the sparse Hessian leaves less, see the
results).*

## The problem

| | the paper | here |
|---|---|---|
| flow | full Stokes, Glen's law n = 3, rate factor from Paterson-Budd | the same; the temperature of a column from Robin's solution |
| bed | no penetration, sliding with friction `exp(beta)` | the same, no penetration by a penalty |
| margins | sea pressure where the ice meets the ocean, no slip on land, no ice shelves | the same |
| mesh | an adapted forest of quadtrees over ALBMAP, extruded into columns of hexahedra, Q_k x Q_{k-2}^disc; its inversion, by its counts, on one layer of Q2 x Q0^disc elements | columns of hexahedra over the ALBMAP grid (5 km coarsened 1x to 32x), Taylor-Hood Q2 x Q1, 1 to 22 layers |
| friction | a field on the bed; by its counts biquadratic, the trace of the velocity's space | bilinear on the grid's cells, or biquadratic (`--friction-order 2`) |
| size | 3.8 million state unknowns, 409 545 parameters | 3.5 million and 31 172 at 20 km with four layers, 4.6 million and 484 908 at 10 km with one layer and the biquadratic friction, 16.7 million and 484 908 with five layers; the forward problem (and a gradient, its adjoint solve to 2e-5) to 1.09 billion, gradient and Hessian action to 104 million |
| data | InSAR surface velocity; the misfit an integral over the surface, noise 10 % of the speed | ITS_LIVE surface velocity, and the InSAR map where ITS_LIVE has none (south of 82.7 S); the same misfit; or the model's own velocity at a known friction |
| prior | `(-gamma Laplacian + delta)^-2`, gamma 10, delta 1e-5 | the same |
| MAP point | inexact Newton-CG | inexact Gauss-Newton-CG; without a factorization, Newton's method with a sparse Hessian (`--map-solver local`) |
| posterior | low rank of the misfit Hessian, 5000 products | the same, grown until its eigenvalues are below 1; or the misfit Hessian as a sparse matrix, from a few hundred to a thousand products (`--hessian local`) |
| predictions | mass flux into the ocean (all margins, East Antarctica, Totten Glacier), linearized | the same, and over posterior samples through the nonlinear model |

## How it is written

* `stokes.py`: the residual density of momentum and mass over the slots
  `(u, p, beta, B, v, q)`, the boundary densities of the bed and the margins, and
  `IceSheet`, which assembles the blocks with the library's `QuadratureKernel` and
  `BoundaryKernel`, solves the forward problem by Newton with a continuation in the
  strain-rate floor, and gives `hm.Model` the adjoint, incremental and parameter-derivative
  operators of the Gauss-Newton Hessian.  Also the two misfits (points, and the integral
  over the surface) and the linear solver for several ranks.
* `gpu_direct.py`: NVIDIA's cuDSS on the monolithic Jacobian, analysed once and
  refactorized in place.  The Jacobian is symmetric, so the adjoint and every incremental
  solve reuse its factorization, and a block of Hessian products is two solves with many
  right-hand sides.
* `matrixfree.py`: the Newton systems without their matrices, for meshes past the memory
  of any factorization.  A product with the Jacobian is one pass of the library's element
  kernels (a forward tangent through the residual), and FGMRES is preconditioned by what
  thin ice suggests: exact solves on every vertical line of nodes, the problem collapsed
  over the depth, and the Schur complement of the lines on patches of columns.  On one
  rank the collapsed problem is factorized on the card, and an inversion runs on this
  solver (`run.py --solver columns`).
* `lowrank.py`: the double pass of `doublePassG`, a block of columns at a time.
* `localhessian.py`: the misfit Hessian as a sparse matrix, from products with combs of
  unit vectors, and the posterior with it (solves, samples) through one sparse system;
  also the Newton step of a MAP solve that has no factorization to lean on.
* `antarctica.py`: ALBMAP and the surface velocity (ITS_LIVE, and MEaSUREs around the
  pole) onto a model grid, the margins, the column temperature, the meshes; and
  `Bedmap3Grid`, the grounded ice and the floating shelves of Bedmap3 on a grid of any
  multiple of its 500 m cell (see "Ice shelves, Bedmap3 and an adapted mesh" below).
* `adaptive.py`: an adapted mesh of columns, a balanced quadtree over a fine Bedmap3 grid
  (fine at the margins, at the grounding line and in fast ice, coarse in the slow
  interior), written as a nonconforming MFEM mesh.
* `run.py`: the inverse problem in stages (data, verify, map, eig, post, qoi), each
  resuming what an earlier run saved.  `scale.py`: the forward problem, a gradient and a
  Hessian action at any size.  `figures.py`: the figures of a run.
* `laplace_check.py`, `laplace_check_local.py`: how Gaussian the posterior of a finished
  run is, with the low rank and with the sparse Hessian.

## Running it

```
python antarctica.py fetch            # ALBMAP, ITS_LIVE and MEaSUREs into data/ (570 MB)
python antarctica.py cache            # the model grids, data/grid_r*.npz
export HIPPYMFEM_DEVICE=gpu HIPPYMFEM_GPU_MEM_FRACTION=0.2

# the synthetic problem at 40 km (--res 8), then its figures; and at 20 km, the size of the results below
python run.py --res 8 --nz 3 --max-cols 8000 --qoi-samples 32 --out out/syn40
python figures.py out/syn40
python run.py --res 4 --nz 4 --block 300 --max-cols 30000 --qoi-samples 32 --out out/syn20
# its posterior with the sparse Hessian in the place of the low rank (144 products): a copy of the folder, or --stages data,map before
python run.py --res 4 --nz 4 --hessian local --reach 120 --stages data,map,eig,post --out out/syn20
# 10 km with one layer, from the 20 km MAP point: bilinear friction, and biquadratic (485 thousand parameters)
export HIPPYMFEM_GPU_MEM_FRACTION=0.45
python run.py --res 2 --nz 1 --init from:out/syn20 --rtol 1e-3 --hessian local --reach 100 --stages data,map,eig,post --out out/syn10
python run.py --res 2 --nz 1 --friction-order 2 --init from:out/syn20 --rtol 2e-3 --hessian local --reach 80 \
    --stages data,map,eig,post --out out/syn10q2
# 10 km with five layers (16.7 million state unknowns), without any matrix: the MAP point by Newton's method with
# the sparse Hessian of the one-layer run, the 1024 products with the combs of its own as eight jobs, the posterior
export HIPPYMFEM_GPU_MEM_FRACTION=0.3
FIVE="--res 2 --nz 5 --friction-order 2 --solver columns --map-solver local --local-from out/syn10q2 --init from:out/syn10q2
      --g-ref 660 --rtol 2e-3 --hessian local --reach 80 --out out/syn10q2z5"
python run.py $FIVE --krylov-rtol 1e-10 --forward-rtol 1e-10 --stages data,map
for k in 0 1 2 3 4 5 6 7; do python run.py $FIVE --krylov-rtol 1e-6 --local-share $k/8 --stages data,map,eig; done
python run.py $FIVE --krylov-rtol 1e-6 --local-share 0/8 --stages data,map,eig,post
# that path against the factorization: five layers at 40 km, both from the one-layer MAP point
python run.py --res 8 --nz 1 --friction-order 2 --hessian local --reach 120 --stages data,map,eig,post --out out/v40z1
FROM="--res 8 --nz 5 --friction-order 2 --init from:out/v40z1 --g-ref 129.1 --rtol 1e-5 --hessian local --reach 120
      --stages data,map,eig,post"
python run.py $FROM --solver columns --krylov-rtol 1e-10 --forward-rtol 1e-10 --map-solver local --local-from out/v40z1 \
    --out out/v40z5mf
python run.py $FROM --out out/v40z5

# the paper's problem with the observed velocities, at 160 km, 80 km and at 40 km from the 80 km MAP point
python run.py --res 32 --nz 3 --data observed --out out/obs160
python run.py --res 16 --nz 2 --data observed --out out/obs80
python run.py --res 8 --nz 3 --data observed --init from:out/obs80 --g-ref 650 --max-cols 9000 --out out/obs40
python figures.py out/obs160 out/obs80 out/obs40 --spectra spectra.png

# with the floating shelves, on Bedmap3 (1.4 GB more data; grids of 40 to 1 km cells)
python antarctica.py fetch --bedmap3
python antarctica.py cache --bedmap3
# the observed problem with shelves at 40 km (the paper's prior), then on the adapted mesh (10 km cells at the
# margins, the grounding line and in fast ice, up to 80 km inland) with the shelves' stiffness inverted with the
# friction, a Matern prior and a floor under the noise (see "A realistic inversion" below)
python run.py --grid bedmap3 --cell 40 --nz 3 --data observed --hessian local --reach 120 --qoi-samples 16 --out out/real40
python run.py --grid bedmap3 --cell 10 --adapt 3 --nz 1 --data observed --shelf-rheology invert --init fit:6 \
    --prior matern --prior-std 2 --prior-corr 150 --noise-floor 5 --max-newton 30 --hessian lowrank --max-cols 12000 \
    --block 500 --qoi-samples 16 --nsamples 8 --out out/real_a10f
# the same with the shelves' stiffness under a prior of its own (std 0.7), from that MAP point; the samples of the
# predictions shared by four GPUs, after the other stages (--stages data,map,eig,post, then --stages qoi --qoi-share k/4)
python run.py --grid bedmap3 --cell 10 --adapt 3 --nz 1 --data observed --shelf-rheology invert --init from:out/real_a10f \
    --prior matern --prior-std 2 --prior-std-shelf 0.7 --prior-corr 150 --noise-floor 5 --max-newton 30 \
    --hessian lowrank --max-cols 12000 --block 500 --qoi-samples 16 --nsamples 8 --out out/real_a10g
# the point spread functions where they are local: the friction alone on a uniform 20 km mesh
python run.py --grid bedmap3 --cell 20 --nz 1 --data observed --init fit:6 --prior matern --prior-std 2 \
    --prior-corr 150 --noise-floor 5 --max-newton 30 --hessian local --reach 120 --qoi-samples 16 --nsamples 8 --out out/real20
# the forward problem with shelves past 2^31 unknowns (PyMFEM over a hypre of 64-bit global indices): a 2 km footprint
# refined to 1 km cells and 8 layers, on the 1 km grid's geometry, at the friction and the shelves' stiffness of that
# inversion, 64 GPUs; then a gradient and a Hessian action there
SH="--grid bedmap3 --cell 2 --solver columns --forcing --coarse-krylov gmres --coarse-maxit 40 --restart 30 --friction-from out/real_a10f"
mpirun -n 64 ../../tools/mpirun_pinned.sh python scale.py $SH --nz 2 --no-derivatives --save-state out/sA
mpirun -n 64 ../../tools/mpirun_pinned.sh python scale.py $SH --nz 4 --refine 1 --fine-cell 1 --no-derivatives \
    --start-from out/sA --save-state out/sB
mpirun -n 64 ../../tools/mpirun_pinned.sh python scale.py $SH --nz 4 --refine 1 --fine-cell 1 --start-from out/sB

# the forward problem, a gradient and a Hessian action at 10 km on 16 GPUs
mpirun -n 16 ../../tools/mpirun_pinned.sh python scale.py --res 2 --nz 4
# more levels, started from that solution
mpirun -n 16 ../../tools/mpirun_pinned.sh python scale.py --res 2 --nz 4 --no-derivatives --save-state out/s4
mpirun -n 16 ../../tools/mpirun_pinned.sh python scale.py --res 2 --nz 8 --start-from out/s4
# without any matrix: the same solve on one GPU, and a mesh refined once (5 km cells, 16 layers) from that solution
python scale.py --res 4 --nz 4 --solver columns --forcing --no-derivatives
mpirun -n 16 ../../tools/mpirun_pinned.sh python scale.py --res 2 --nz 8 --refine 1 --solver columns --forcing \
    --no-derivatives --start-from out/s4
# a size whose solve fits no job: the same work at every size, timed on every rank, without a solve
mpirun -n 16 ../../tools/mpirun_pinned.sh python scale.py --res 2 --nz 8 --refine 1 --solver columns --measure --out out/m.json
```

`antarctica.py fetch` and `cache` need `netCDF4`, `rasterio` and `pyshp` to read the
datasets, and `fetch` a connection to the internet, which on a cluster is the login
node's.  The direct solver needs `cupy`, `nvmath-python` and `nvidia-cudss-cu12`, the
matrix-free one `cupy` (and on one rank cuDSS where it is installed); `--solver scipy` runs
the small meshes on the host.  A 20 km inversion takes an 80 GB card; the products and the
posterior of the five-layer one at 10 km ran on such cards too, with half the card for JAX
(`HIPPYMFEM_GPU_MEM_FRACTION=0.52`).

`scale.py --measure` (with `--solver columns`) times a residual, the preconditioner's
set-up, a product with the Jacobian and an application of the preconditioner, each once and
`--repeats` times more, and `--krylov-its` Krylov iterations whatever the residual does
(the set-up is repeated after them: with many layers it is the longest part, and a job that
ends in it has the rest), and writes every rank's own seconds as the minimum, the mean and
the maximum over the ranks, with the sizes and the memory of a rank; `--krylov-count` adds
the iterations of one solve to `--rtol`.  The state is the solution of `--start-from`, or
without it the shallow-ice velocity of the grid, which takes no solve (a solve there takes
more iterations than at a solution: 18 where the Newton steps of the same 80 km mesh take
11 to 14).  Its timers wait for the card, so that the seconds of
a part are that part's own.

On a cluster, `ICESHEET_DATA` names another folder than `data/` for the datasets and the
grids (a scratch file system, a copy on every node of a job); `scale.py` on several ranks
reads its grid on the first one and has to find it there.  On several ranks each compiles
CuPy's kernels in a folder of its own, a copy of the one that `CUPY_CACHE_DIR` names
(`~/.cupy/kernel_cache` without it), and two of them return there what is new: with the
variable set to a folder of the node or of a scratch file system, nothing is read from the
home directory or written to it.

Both solvers are written for NVIDIA cards: the direct one is cuDSS, and the matrix-free
one does its solves on the columns, its probing and its patches with CuPy.  On the cards
of another vendor the direct solver does not exist; the matrix-free one runs on AMD's
with CuPy's ROCm build (`cupy-rocm-7-0` 14.2 beside JAX's ROCm plugin, on MI250X; CuPy
then wants `ROCM_HOME`), the two handing each other their arrays as on NVIDIA's: the
synthetic problem at 160 km (`run.py --res 32 --nz 2 --solver columns --stages data,map`)
finds its MAP point in 9 Gauss-Newton iterations there, and the Scale section has the
solver's times.

## Results

**A test with a known answer** (`--data synthetic`).  The data are the model's own surface
velocities at a known friction, with the noise of the observed problem's misfit: 10 % of
the speed, independent per 80 km x 80 km of surface.  On one H200 (the products of the
last column on eight cards, a job each):

| | 20 km, 4 layers | 10 km, 1 layer | 10 km, 1 layer, biquadratic friction | 10 km, 5 layers, biquadratic friction |
|---|---:|---:|---:|---:|
| parameters | 31 172 | 122 839 | 484 908 | 484 908 |
| state unknowns | 3.46 million | 4.61 million | 4.61 million | 16.74 million |
| linear solver | cuDSS | cuDSS | cuDSS | none of the mesh's size (`--solver columns`) |
| MAP point: Gauss-Newton iterations, CG iterations | 23, 767 | 16, 578 | 11, 274 | 2 Newton steps with the third column's sparse Hessian |
| correlation of the MAP point with the truth | 0.955 | 0.954 | 0.957 | 0.955 |
| low rank: eigenpairs, Hessian products, time | 5750, 11 540, 39 min | 6350, 12 740, 109 min | stopped at 1270 eigenpairs after 2.5 h | |
| standard deviation of the log friction with it | 1.50 to 0.56 | 1.48 to 0.54 | | |
| sparse Hessian: reach, Hessian products, time | 120 km, 144, 21 s | 100 km, 400, 74 s | 80 km, 1024, 222 s | 80 km, 1024, 6.1 GPU-hours |
| its error on white vectors, on prior samples | 1.1 %, 1.9 % | 0.7 %, 2.2 % | 0.5 %, 2.8 % | 0.5 %, 3.3 % |
| standard deviation of the log friction with it | 1.50 to 0.49 | 1.48 to 0.45 | 1.48 to 0.43 | 1.48 to 0.45 |
| 1012 posterior draws with it | 84 s | 164 s | 284 s | 350 s |

The 20 km run starts from the prior mean and stops at a gradient reduction of 1e-5.  The
one-layer runs at 10 km start from its MAP point (`--init from:`), whose misfit is already
at the level of the noise, and stop where their gradients stop falling (5e-4 and 3e-4 of
the first, the cost constant to seven digits).  The third has a biquadratic friction on
its one layer of elements: the discretization of the paper's inversion as its
counts give it away (3 785 889 = 9 x 409 545 + 99 984: three levels of three velocity
components at every node of the friction, and one pressure per element), here on 119 561
columns where the paper has 99 984.  The standard deviations are root mean squares over
the nodes; the error of the sparse Hessian is measured against the Hessian's own products
with eight vectors it was not made from.  The last column is the third with five layers of
elements, on the solver that has no matrix (below).

**Low rank, or the matrix itself.**  The velocity is observed everywhere and answers to
the friction under it, so a column of the misfit Hessian is a positive bump around its
node: at 20 km it is 52 %, 15 %, 4.5 % and 1.5 % of its diagonal entry 20 to 40, 40 to
60, 60 to 80 and 80 to 100 km away, with 99 % of it within 130 km (within 92 km at
10 km), and its negative entries are 0.2 % of the positive ones.  Such a matrix has
thousands of eigenvalues above 1, more on every finer grid until the data's own
resolution is reached, and a slow tail (at 20 km 5227 above 1, and still 0.3 at the
8000th of 31 172).  A low rank pays for every one of them with two products, and the
randomized one is least accurate where the spectrum is flat: with 5770 columns it finds
4557 of the 5227, its last eigenvalue is 0.32 where the matrix has 0.78, and the
standard deviation it gives is 15 % too high.  On its own draws the low rank of the
40 km run (4100 eigenpairs) holds 52 % of the Gauss-Newton curvature
`1/2 delta^T H delta`; that test costs a few products and says when a low rank is not
enough.

`--hessian local` (`localhessian.py`) takes the entries of the matrix instead.  The sum of
the unit vectors of every `s`-th node in x and in y is a comb; where its teeth are further
apart than two reaches of a column, one product gives the columns of all of them, and
`s^2` combs cover every node: `(2 reach / node spacing)^2` products, whatever the number
of parameters and the rank.  The posterior precision is that sparse matrix plus the
prior's `A M^-1 A`, solved through the sparse system `[[H, A], [A, -M]]`: factorized by
cuDSS while it is small, and by conjugate gradients preconditioned with the same system
for the Hessian lumped onto its diagonal on the fine grids (29 to 32 iterations).  A
sample is one such solve with the prior's noise and one adjoint solve, and the pointwise
variances are mean squares of 1000 samples.  The number of products does grow as the
grid is refined under a fixed reach; the point spread function method of Alger,
Hartland, Petra and Ghattas (SIAM J. Sci. Comput. 2024), which interpolates columns
taken at scattered points, removes that.

How far to reach is a matter of a few percent.  At 20 km a reach of 80 km (64 products,
errors of 3.8 % and 5.3 %) gives the standard deviation of 120 km, 0.486.  At 10 km with
the biquadratic friction, 40 km (256 products, 2.6 % and 8.7 %) gives 0.41 where 80 km
gives 0.43.  A cut-off loses the tail of every row, 8 % of the sum of the rows at 40 km,
and that sum is known, since the responses of the combs add up to `H 1`.  Three ways of
keeping it were tried on the 256 products, and all do worse on samples of the prior, where
the cut-off is 8.9 % off: the tail on the diagonal (12 %), the rows scaled (10 %), and a
taper to zero at the reach with what it takes on the diagonal (22 %, and a standard
deviation of 0.37 for 0.49 at 20 km).  They are exact on a constant, but a sample of the
prior is not smooth across a column of this matrix: the row sums in the place of the
matrix are 27 % off on one.

A cut-off matrix need not be positive, and on a grid too coarse for its reach it is not:
at 160 km (2013 parameters, combs 480 km apart, errors of 11 % and 9 %) the sparse Hessian
plus the prior has 25 negative eigenvalues, and what its solves give has variances up to
60 times the prior's at 3 % of the nodes.  The run stops there: the factorization of the
sparse system reports its inertia, and the conjugate gradients stop at a negative
curvature.  A variance above the prior's, which data cannot cause, is reported as well; on
the 20 km and 10 km grids none is, beyond the noise of the 1000 draws.

**Five layers, without a matrix.**  With two layers the factors of the 10 km mesh no
longer fit an H200 next to the element kernels, and with five (16.7 million unknowns) they
would take some 300 GB.  `--solver columns` runs the inversion on `matrixfree.py` instead,
on one card: the forward solve at the true friction takes 530 s (31 Newton steps), an
adjoint solve 17 s and a Gauss-Newton Hessian product 21 s.  What the factorization gave
is replaced in three places:

* The MAP point is found by Newton's method with a sparse Hessian that exists already,
  that of the one-layer run (`--map-solver local --local-from`):
  `m <- m - alpha (H_s + R)^-1 g`, with `alpha` halved from 1 until the cost falls.  From
  the one-layer MAP point two iterations bring the gradient to 7e-4 of that run's first,
  in 5 minutes.
* The products with the combs are one pair of solves each and are shared over jobs
  (`--local-share k/N`): 1024 products in eight jobs of 52 minutes, 6.1 GPU-hours, on H200
  and H100 cards alike.  The low rank of the one-layer run with the bilinear friction
  took 12 740.
* The misfit's part of a posterior draw, an adjoint solve above, comes from a Lanczos
  square root of the sparse matrix (`--draws lanczos`), so that a draw needs no solve of
  the Stokes problem.  On the one-layer problem the two kinds of draws give the same
  standard deviation (0.433 and 0.433 with 1024 products; 0.412 and 0.420 with 256).

The sparse Hessian of the five-layer problem is as local as that of one layer (errors of
0.5 % and 3.3 % with 1024 products, 2.6 % and 8.9 % with 256), the conjugate gradients
take 31 iterations, and the standard deviation of the log friction falls from 1.48 to
0.453 (0.434 with 256 products; 0.433 with one layer and 1024).

At 40 km both solvers hold five layers (1.05 million state unknowns, 30 927 parameters),
and the two paths give the same answer from the same start, the one-layer MAP point.  The
MAP points have the same cost to seven digits and differ by 0.001 in the log friction at
the most; the sparse Hessians have the same errors (1.2 % and 1.6 %); the standard
deviations are 0.438 without a matrix (its own products, Lanczos draws) and 0.439 with the
factorization (block products, adjoint draws), the same node by node within the noise of
the draws.  To bring the gradient to 1e-5 of the one-layer run's first, Newton's method
with the one-layer Hessian takes 34 steps of a quarter to one and 262 s, Gauss-Newton-CG
on the factorization 9 iterations, 318 CG iterations and 590 s.

The short steps are not the one-layer Hessian's doing.  With the five-layer problem's own
sparse Hessian as the matrix (its 144 products taken after four steps), the same
reduction of the gradient takes 12 steps where the one-layer Hessian takes 29, still of a
quarter to one; and Gauss-Newton-CG on the factorization stalls as well (two of its nine
iterations lower the gradient by 6 % and 18 %) and ends on a half step.  That points to
the Gauss-Newton approximation at a misfit at the level of the noise, which converges
linearly whatever solves its systems.  What it costs is little: after those four steps
the estimate is within 1.4 % of a posterior standard deviation (root mean square) of the
converged one.  The 10 km estimate of the table, stopped after two steps, moves by 2.5 %
of a standard deviation when it is continued with its own sparse Hessian (less than 0.18
of one at 99.9 % of the nodes), while the cost falls by 3.5 of 476 593.

The five-layer estimate is the one-layer one to 0.024 in the log friction (root mean
square; correlation 0.9997), although the two models differ: at their MAP points the flux
into the ocean is 9685 Gt/a with five layers and 8361 with one.  Each model fits its own
data, made at the same friction with the same noise, so this test says that the inversion
works with five layers, not what the layers would change in an inversion of observed
velocities.

**How Gaussian the posterior is.**  `laplace_check.py` draws from the
Laplace posterior, solves the nonlinear problem at every draw and compares the negative
log posterior `J` with its quadratic model.  At 80 km (2042 parameters, every eigenpair
kept): along single eigenvectors, two standard deviations to either side, `J - J_MAP` is
1.97 and 2.03 for the first (eigenvalue 997), 1.99, 2.01 and 1.88 to 2.13 for eigenvalues
100, 10 and 1, where a Gaussian has 2; at 48 joint draws it exceeds the quadratic model
by 32 +- 10 on 1027.  Direction by direction the posterior is Gaussian to a few
percent, and its variances are about 3 % smaller than the Laplace ones; as a joint
density the two are some 50 nats apart, so that draws of the Laplace posterior are of
no use as importance samples (an effective sample size of 2.4 of 48).

`laplace_check_local.py` is the same test for the posterior of the sparse
Hessian, on the finer grids:

| | parameters | draws | `J - J_MAP` above its Gauss-Newton quadratic | of the quadratic | of its misfit part |
|---|---:|---:|---:|---:|---:|
| 40 km, 1 layer | 30 927 | 24 | 456 +- 63 | 2.9 % | 13 % |
| 40 km, 5 layers | 30 927 | 24 | 470 +- 54 | 3.0 % | 14 % |
| 20 km, 4 layers | 31 172 | 3 | 466 +- 29 | 3.0 % | 15 % |
| 10 km, 5 layers | 484 908 | 12 | 760 +- 56 | 0.3 % | 20 % |

(the spread is over the draws).  The draws themselves are those of the Gauss-Newton
Laplace posterior: their quadratic form with the Hessian's own products is the half of the
number of parameters to 0.1 % (0.4 % at 20 km, where the sparse matrix is the one of 64
products).  The excess is what the misfit has beyond second order, a seventh to a fifth of
its quadratic part; at 10 km most of the 484 908 directions are the prior's, which is
exactly quadratic, so the same excess is a smaller share of the whole.  Along a draw it is
even and of fourth order: 422 at the draw, 398 at its mirror image, 28 to 50 at half its
length and 6800 to 8900 at twice.  The posterior is stiffer than its Laplace approximation
far from the MAP point, not skewed.

| mass flux into the ocean (Gt/a), 20 km | truth | at the MAP point, linearized std | over 32 posterior samples |
|---|---:|---:|---:|
| all the margins | 5588.3 | 5283.0 +- 61.1 | 5577.1 +- 72.5 |
| East Antarctica | 2779.1 | 2590.1 +- 45.1 | 2742.7 +- 53.8 |
| Totten Glacier | 34.42 | 29.0 +- 3.7 | 29.1 +- 4.1 |

The flux at the MAP point, the paper's prediction, is below the truth by five of its
linearized standard deviations for all the margins and four for East Antarctica.  The
samples pushed through the nonlinear model lie higher and spread wider, because the flux
is convex in the friction: the truth is 0.2 and 0.7 of their standard deviations above
their mean.  For the Totten Glacier both are 1.3 to 1.5 standard deviations below the
truth.  (These are with the low rank of the 20 km run.)

**The paper's problem** (`--data observed`).  Two settings differ from the paper's
statement.  Observations count as independent at 80 km (`--obs-spacing`), not per km2: with
independent noise of 10 % per km2 the eigenvalues come out a few thousand times those of
the paper's Figure 5, and with 80 km at their level.  And the prior's operator has the
Robin boundary condition (`--prior-bc`), since the natural one leaves islands of a few
cells a standard deviation above 1000.  The friction is also capped smoothly at the
penalty that holds the ice on the bed, where a frozen bed leaves `beta` undetermined.

![The eigenvalues of the prior-preconditioned misfit Hessian on three meshes and those of the paper's Figure 5](spectra.png)

*The spectrum does not depend on the mesh where the meshes share it, and lies below the
paper's.*

| | 160 km | 80 km | 40 km | the paper |
|---|---:|---:|---:|---:|
| parameters | 540 | 2 042 | 7 953 | 409 545 |
| largest eigenvalue | 2.9e7 | 2.7e7 | 2.1e7 | 4.7e7 |
| eigenvalues above 1 | 517 | 1 859 | 3 020 | about 3 800 |
| flux through all the margins (Gt/a) | 2421 +- 103 | 2513 +- 127 | 2707 +- 103 | 1171 +- 1080 |

The velocities are those of ITS_LIVE, which is made from Landsat images and has none
south of 82.7 S, a tenth of the sheet; there they are those of the MEaSUREs InSAR map (the
paper's data, in a later version), which agree with ITS_LIVE to about a tenth of the
speed where both exist and the ice moves faster than 5 m/a.  The grounding lines of the
southern Ross and Filchner-Ronne ice shelves lie in that region.  Without it the 40 km run
has 77 fewer eigenvalues above 1, a flux of 2798 +- 138 Gt/a, and a posterior standard
deviation of the log friction above 2 at 14 % of the nodes instead of 6 %.

**Scale.**  One GPU per rank, the mesh cut into whole columns.  With `--solver dd`, FGMRES
is preconditioned by every rank's factorization of its velocity block:

| grid, layers | unknowns | GPUs | forward solve | gradient | Hessian action |
|---|---:|---:|---:|---:|---:|
| 20 km, 4 | 3.5 million | 8 | 412 s | 28 s | 43 s |
| 10 km, 4 | 13.7 million | 16 | 1018 s | 57 s | 147 s |
| 5 km, 4 | 55.0 million | 60 | 1558 s | 48 s | 174 s |
| 5 km, 8 | 103.6 million | 60 | 968 s | 107 s | 324 s |

The 5 km grid is ALBMAP's own.  The 8-layer solve starts from the 4-layer solution,
interpolated along the columns (`--save-state`, `--start-from`): 8 Newton steps, where
the solve from rest takes 28.  The adjoint and incremental solves take the same number of
Krylov iterations with 4 and with 8 layers (108 and 110 for the gradient).

The factors fill the cards at 104 million unknowns.  `--solver columns` (`matrixfree.py`)
has no matrix and no factors of the mesh's size:

| grid, layers | unknowns | GPUs | forward solve | Newton steps | Krylov iterations a step |
|---|---:|---:|---:|---:|---:|
| 20 km, 4 | 3.5 million | 1 | 540 s | 29, from rest | 17 |
| 5 km, 8 | 103.6 million | 60 | 330 s | 8, from 4 layers | 52 |
| 2.5 km, 22 | 1.09 billion | 60 | 3 969 s | 17, from 5 km | 32 |

In the first two every linear solve goes to 1e-6, as in the table above; in the last its
tolerance is chosen step by step between 1e-2 and 1e-6 (`--forcing`).  At 5 km it is the
solve of the table above step for step (the same residuals to their last digit, the same
flux of 11 346 Gt/a) in a third of the time; at 20 km one GPU (an L40S) does what took
eight slices, with the flux of the direct solver (5588 Gt/a).  The last is the 5 km mesh
with 11 layers refined once (`--refine 1`): 42.4 million elements, 1 090 230 636 unknowns,
on 60 slices of 48 GB, started from the 5 km solution, which MFEM carries through the
refinement.  Its 3 969 s are Newton's method over seven 16-minute jobs, the residual down
to 8e-12 of the loads.  A gradient
there (the preconditioner at the solution, 135 s, and one adjoint solve) does not fit a
job to the 1e-6 of the other rows: the adjoint solve is at 1.7e-5 after 153 iterations and
490 s when the job ends, and the gradient's norm is by then the same to five digits as with
the solve stopped at 4e-4.

How it is preconditioned, and why not the usual way.  The velocity block gets exact solves on
every vertical line of nodes (block tridiagonal, all the lines of a rank at once), the
problem collapsed over the depth (three unknowns a column; conjugate gradients with an
incomplete factorization, since multigrid finds nothing to coarsen where the bed holds every
column), and the lines again.  For the Schur complement the usual choice, the pressure mass
over the viscosity, is what fails on thin ice: it holds modes that live in a column near the
bed and its neighbours up to 600 times too stiff, and the Krylov count grows with the mesh
(29 iterations to a tolerance of 1e-6 at 40 km, 111 at 20 km).  The Schur complement of the
lines themselves, inverted on patches of 3 x 3 columns of pressure nodes, brings 23 and 31.
The count still grows with the mesh in the solves above: 15 to 20 iterations a step at
20 km, 34 to 75 at 5 km and 79 at 2.5 km, all to 1e-6.

**On AMD cards, to 4096 GPUs of Frontier** (MI250X; a rank has one of a card's two GPUs;
`--solver columns`).  Two parts of the solver were slow on these cards alone and are
written otherwise now.  The dot products of the Krylov vectors went through the card's
BLAS, and AMD's takes one thread a row for a few long rows: 170 ms for 4 to 40 rows of
4.7 million unknowns on an MI210, more than the rest of an iteration; as sums over
stretches of 1024 entries they take 0.3 to 2 ms (`ColumnStokes.dots`).  And the probing of the Schur
complement takes the levels of a colour several at a time, since most of a product is
the pass over the element matrices of `B` and the launches of the solves on the columns.
At 24 levels and 4.7 million unknowns on one GPU a set-up went from 11.5 to 5.4 s and a
Krylov iteration from 0.60 to 0.23 s; the forward solve of the 160 km mesh refined three
times (20 km cells, 24 levels, 18.5 million unknowns) takes 196 s on 4 GPUs, 23 Newton
steps, where 198 s had held the first 8 (the run ended there on the launch queue's fault).

`scale.py --measure` times the same work at every size on every rank's clock, at the
shallow-ice state.  `--res R --nz 3 --refine 3` on 4 (32/R)^2 ranks gives every rank
about 7 500 columns of 24 layers and 4.6 million unknowns (one rank: `--res 32 --nz 6
--refine 2`):

| GPUs | cells | unknowns | set-up of the preconditioner | product with the Jacobian | Krylov iteration | inner iterations | with `--coarse-maxit 4` | Krylov iterations of a solve |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 km | 4 672 380 | 5.4 s | 0.061 s | 0.228 s | 1.0 | | 17 |
| 4 | 20 km | 18 505 260 | 5.7 s | 0.064 s | 0.267 s | 3.5 | | 23 |
| 16 | 10 km | 73 839 464 | 6.0 s | 0.066 s | 0.300 s | 5.3 | 0.283 s | 34 (35) |
| 64 | 5 km | 295 733 316 | 6.2 s | 0.066 s | 0.343 s | 8.7 | 0.284 s | 70 (70) |
| 256 | 2.5 km | 1 179 866 104 | 6.4 s | 0.066 s | 0.402 s | 13.2 | 0.286 s | 257 (251) |
| 1024 | 1.25 km | 4 699 239 648 | 6.4 s | 0.066 s | 0.439 s | 16.0 | | |
| 4096 | 0.625 km | 18 927 600 204 | 6.8 s | 0.066 s | 0.488 s | 18.9 | 0.289 s | |

What a rank computes on its card holds: the element passes of an iteration take 0.173 s
on one GPU and 0.182 s on 4096 (95 %), a product 93 %, the set-up 80 % (0.15 s of the
1.4 s it loses were the probing's batches in these runs: 13 levels fitted a product on 1,
4, 16 and 1024 ranks and 12 on 64, 256 and 4096, where a colour then took a third product
for its last level; such a level now goes with the product before it).  What does not is
the collapsed problem, solved on the host by conjugate gradients with an incomplete
factorization of every rank's part: one inner iteration on one rank, 19 on 4096, and the
iteration at 47 % of one GPU's.  With four inner iterations at most (`--coarse-maxit 4`)
a solve takes the same outer iterations (the last column, in parentheses) and an iteration
0.289 s on 4096 GPUs, 79 %; a whole forward solve on 8 GPUs is the same step for step
with 20, 4 and 2 of them.  Algebraic multigrid in the factorization's place (`--coarse
amg`) took more inner iterations and four times the time on 4 and 8 GPUs.  The outer
iterations grow as the cells narrow, as said above: 257 from this state at 2.5 km.  At
1.25 and 0.625 km no solve was run to its end: twenty iterations take the residual down by
0.25 and 0.06 % there (7.5 % at 2.5 km, 94 % at 5 km), which is not on the way to 1e-6
within the 300 that are allowed; this state is harder than a solution (79 iterations at
2.5 km above).

With 88 layers (`--nz 11`; one rank: `--res 32 --nz 22 --refine 2`) a rank has 16.7
million unknowns, and 4096 of them 68 330 755 212, the mesh of the 1.09 billion above
refined twice more: a set-up takes 125 s on one GPU, 131 s on 64 and 133 s on 4096, a
Krylov iteration (four inner iterations at most) 0.72, 0.79 and 0.80 s, a product 0.21
and 0.22 s; a rank holds 25 GiB of its card in CuPy and 8 in JAX.  The probing is 124 of
those 133 s: at 88 levels few of them fit a product, and its cost is in the dense
columns it carries, 1.7 kB an element and level.

The exchanges of the solver go through host memory also where MPI could take the cards'
own (they are a megabyte each, and from CuPy's arrays with Cray MPICH's GPU support runs
hung now and then on 8, 256 and 1024 ranks).

**The flux at a given friction depends on the mesh.**  At the friction of these runs it is
4412, 5588, 10 295 and 11 266 Gt/a on the 40, 20, 10 and 5 km grids with 4 layers, 11 346 with
8 layers at 5 km, and 17 252 on the refined mesh, where the nodes on the margins that face
the ocean move 1.4 times faster than at 5 km (the median) and those more than eight cells
inland 1.03 times.  Refining the 80 km mesh twice without changing its geometry or its
friction takes the flux from 3792 to 12 458 to 45 426 Gt/a.  The speed-up is at the margins
that face the ocean: after one refinement the nodes on them move 2.3 times faster (the
median), the medians of the others stay within 15 %, and the median speed of the sheet goes
from 8.6 to 9.4 m/a.  It does not come from the penalty that holds the ice on the bed (with
penalties from 1e6 down to 1e2 the flux stays within 2 %).  Those margins are cliffs of
grounded ice with the sea's pressure on them and no ice shelf, and coarse cells do not
resolve the outflow at them.  The inversions with observed velocities are steadier across
meshes (2421, 2513 and 2707 Gt/a at 160, 80 and 40 km): there the data hold the velocity at
the margins.

## Ice shelves, Bedmap3 and an adapted mesh

The problem above follows the paper: grounded ice on ALBMAP, its margins cliffs with the
sea's pressure on them.  Three of its limits are lifted here, each as an option, so that
the runs above stay as they were.

**The margin rule.**  A cell that is not ice had no ice-weighted bed, and the rule that
tells a margin facing the ocean from one on land took that empty mean as 0 m: every
nunatak beside a bed below sea level had sea water against its rock.  On the 5 km grid
150 of 11 974 such sides faced no sea at all (91 of them holes in the sheet, the Prince
Charles Mountains among them); the ice beside them ran at up to 117 km/a, 202 km/a on the
mesh refined once, and 18 % of the flux "into the ocean" at the synthetic friction went
through them.  The rule now takes the bed of the cell across from ALBMAP and asks for
water in it, and a grid cached before the fix says so when it is read.

**Bedmap3 and the shelves** (`--grid bedmap3 --cell KM`, `antarctica.Bedmap3Grid`).  The
geometry is Bedmap3's (Pritchard et al., Sci. Data 12, 2025: 500 m grids of the surface,
the thickness, the bed and the kind of ice, CC BY 4.0, `antarctica.py fetch --bedmap3`),
on a grid of any multiple of its cell.  The model holds the grounded ice and the floating
shelves, 13.56 million km^2, 1.55 million of them shelves:

* a shelf's base has no friction; the sea's pressure acts on it, and a buoyancy spring
  `rho_w g dt (u . n)(v . n)` (dt = 1 a, the water's pressure at the base displaced by
  `dt u . n`, as in Durand et al. 2009) holds the vertical motion that nothing else holds
  in a diagnostic solve;
* a shelf floats in the model's densities: its base is at `-rho_i / rho_w H`, and so are
  the nodes of the grounding line (a mean over a grounded and a floating cell put the first
  row of a shelf hundreds of metres too thick for its draft, a megapascal of weight that
  nothing held, and a hinge of the ice at 1700 km/a at 40 km);
* a shelf's temperature goes linearly from the surface's to sea water at its freezing
  point at the base;
* the margins are told apart by what lies across them, water or land, so that a nunatak
  is land; a calving front (a shelf's margin facing the ocean) has an attribute of its own;
* the friction is a field on the grounded footprint, and the misfit holds the velocity of
  the grounded ice (`--shelf-data all` adds the shelves').  With `--shelf-rheology
  invert` the parameter holds the log of the shelves' stiffness too, `B exp(theta)` on
  them: the rate factor follows the parameter, the gradient and the Gauss-Newton blocks
  take its derivative (the library's kernels give it as they give the friction's), and the
  misfit holds the shelves' velocity;
* the predictions are, in each region, the discharge of the grounded ice (across the
  grounding line and through the grounded margins that meet the sea: the quantity of
  Rignot et al. 2019 and Davison et al. 2023, about 2000 Gt/a), the part of it that
  crosses the grounding line into the shelves, and the calving flux through the shelves'
  fronts (1089 +- 139 Gt/a in Rignot et al. 2013).

The flux across the grounding line is a volume integral, `-int u . grad(chi) dx`, with
`chi` 1 at the nodes of the grounded ice and 0 at the other nodes of the shelves: it is
linear in the state, as a prediction must be for its adjoint.

**An adapted mesh** (`--adapt L`, `adaptive.py`).  The cells of a fine Bedmap3 grid are
grouped into square leaves of 1 to `2^L` of them: a leaf holds ice of one kind only, every
cell whose kind differs from a neighbour's (the margins and the grounding line) is a leaf
of its own, ice faster than 100, 30 and 10 m/a (`--adapt-speeds`) is in leaves of 1, 2 and
4 cells at the most, and neighbouring leaves differ by one level (2:1).  Margins and
grounding lines are resolved at the fine grid's cell, and a larger leaf has neighbours of
its own kind all round.  The mesh is nonconforming: it is written in MFEM's format v1.1,
whose `vertex_parents` declare the hanging vertices (each where its parents' edge puts it,
so the mesh is watertight), and the library's prolongation constrains the fields there.
At a 10 km cell with three levels the sheet is 40 231 leaves (30 261 of 10 km, 7142 of
20, 2169 of 40 and 659 of 80) where the uniform grid has 135 709 cells.  The matrix-free
solver needs whole conforming columns and does not take it; the direct solver does.

**A refined mesh on finer geometry** (`scale.py --fine-cell KM`).  Uniform refinement
places the new vertices by the columns' own geometry, bilinear across a cell; with a finer
grid of the refined cells' size every vertex keeps its height in its column on that grid's
base and surface (99.5 % of them at 5 km; a vertex where the finer grid has no ice, or ice
of the other kind, keeps its place), and the temperature follows.  A vertex of a floating
cell moves only onto a node of the finer grid that touches a floating cell too: the first
rule, a floating fraction within 0.5, moved 412 corners of shelf cells onto grounded nodes
at 10 km (8341 at 1 km), Ross Island's cap among them, so that a cell with no friction at
its base had a corner 1.3 km above the sea; the ice there ran at 145 km/a, and the discharge
of the grounded ice at 10 km with eight layers came out 6058 Gt/a where it is 2917 Gt/a
without the finer geometry.

**Past 2^31 unknowns.**  A space of more unknowns than a 32-bit `HYPRE_BigInt` numbers
stops MFEM (the 2.5 km mesh with 44 layers, 2 155 283 262 unknowns, did).  PyMFEM's own
build makes hypre with 64-bit global indices when its CMake gets
`HYPRE_ENABLE_MIXEDINT=ON` and SWIG gets `-DHYPRE_MIXEDINT` (and, with GCC 14,
`-Wno-error=incompatible-pointer-types` for hypre's Euclid, which mixed integers do not
support and nothing here calls); every suite of the library passes on that build.  The
grid of 1 km cells is 5.2 GB, and the first rank sends it to the others one array at a
time (a pickled dictionary of them all is one message, which MPI refuses past 2^31 bytes).

**With the shelves at 2 km on 64 GPUs the matrix-free solver stalled, and why.**  The
chain above (its first step: 2 km cells, two layers, from rest, 214 million unknowns, at
`real_a10f`'s friction and stiffness) took 41 FGMRES iterations for its first linear solve
and then stopped at the 300 of its cap three times, at 2.7e-2, 0.21 and 0.85 of the first
residual, every solve of the collapsed problem at its own cap of 40 iterations: 4 Newton
steps in a job of two hours, 6519 s of it solving, nearly all in the collapsed solves.
Four things were wrong, found on one node with the 64 ranks of that run (8 a card, the
same partition), on the collapsed matrix itself (`HM_DUMP_COLLAPSED`, `coarse_bench.py`)
and on the Ritz values and vectors of the stalled solves (`HM_KRYLOV_DIAG`,
`HM_DUMP_RITZ`):

* *The collapsed problem.*  `HypreILU` is hypre's block-Jacobi ILU, one factorization a
  rank: on the 41 million unknowns of the 2 km collapsed matrix GMRES with it takes more
  than 100 and 91 iterations to 1e-2 for the solver's first two right-hand sides.  BoomerAMG
  on u, v and w does no better (82 and 75; a V-cycle takes the residual down by 0.92): on
  a grounded column the penalty on the normal velocity is most of the column's own block
  and ties w to u and v, 98 % of the off-diagonal of the rows of u and v, which multigrid
  on the unknowns one by one does not see.  `--coarse-frame bed` takes those columns'
  unknowns in the frame of their bed and leaves the normal one to the solves on the
  columns (`ColumnStokes._bed_frame`; 12.0 of the 13.6 million columns): 19 and 11
  iterations with `--coarse amg`.  Two V-cycles of it alone (`--coarse-krylov none
  --coarse-maxit 2`), a preconditioner that is the same linear operator at every
  application, leave FGMRES's count as four iterations of GMRES do and take two thirds of
  the time (2.6 against 3.9 s an iteration on one node).  The hypre matrices of the frame
  (`RAP`, `ParAdd`) are the library's to free (`take_ownership`): PyMFEM leaves them to
  nobody, and their 0.7 GB a rank and linearization point filled a node's memory after
  eleven Newton steps.
* *Pockets of ice that rock holds.*  A cell with rock across three of its sides, or two
  cells that touch at a corner only, has nearly all of its velocity fixed by the
  penalties, and next to nothing holds the pressure in it: 87 % of the pressure's residual
  of a stalled solve was on six such nodes in the Antarctic Peninsula, ice 62 to 73 m
  thick.  A strip one cell wide between rock on opposite sides is the same: the last
  negative eigenvalue (-0.06) had its vector on a few columns of one in the Dry Valleys,
  ice 100 to 170 m thick on a bed that falls 700 m from one node to the next.  Version 4 of
  the Bedmap3 grids leaves both out (`antarctica._clear_pockets`: 49 cells at 10 km, 408 at
  5 km, 3104 at 2 km, 9957 at 1 km).
* *The penalty across columns.*  Integrated with the faces' Gauss rule the penalty ties
  the normal velocities of neighbouring columns with its 1e6.  The solves on the columns
  hold a column's own part of it only: their largest eigenvalue on the velocity block is
  3.8 to 4.9 where one sweep of damping 0.6 grows whatever is past 3.33, and the Schur
  complement of the columns is not that of the system on the pressure at the bed.  The
  preconditioned system had eigenvalues of 0.005 to 0.08 and, in the third linear solve,
  of -0.16 to -0.004; their vectors are the normal velocity at the bed on
  the steepest hundredth of it (slopes near 0.2 and more) and, on the solution's side, the
  pressure of the lowest layer there.  FGMRES found them one by one (300 iterations to
  1.9e-2) and with 30 vectors a cycle not at all (0.59 after 140).  `--penalty lumped`
  integrates the penalties at the faces' nodes (`fem.boundary.nodal_rule`), where they
  couple no two nodes: the largest eigenvalue is 1.7 to 3.2, no Ritz value below 0.1, and
  the first two linear solves take 14 and 19 iterations where they took 27 and 94 to 150.
  The sweep's damping also follows the largest eigenvalue now, estimated by ten steps of
  Lanczos at every linearization point (the power method's three steps took it for 1.7 to
  3.2 over a solve where it was 3.4): 0.47 where it is 3.65.
  At 20 km the lumped penalty moves the discharge from 1444 to 1436 Gt/a and the calving
  from 1292 to 1290; its forward solve takes 2 to 11 iterations a linear solve where the
  consistent one takes 9 to 24.
* *The forcing.*  The first Newton step of a stage of the continuation, nearly linear,
  takes the residual down by 100, and Eisenstat and Walker's rule then asked 9e-5 of the
  second, which the stage's own tolerance (1e-3 of its first residual) did not need: 0.05
  ended it.  A start interpolated to a refined mesh does the same (one Krylov iteration
  takes out what it violates, and 1.1e-5 was asked of the next: 300 iterations for a step
  that took the residual down by 4 %).  The tolerance is now no tighter than half of what
  is left to the stage's, nor than a tenth of the step before's.

With all of it, the 2 km step from rest (213.7 million unknowns, 64 ranks on one node with
8 cards) converged: 46 Newton steps in the five stages of the continuation, to 5e-9 of the
last stage's first residual, 6979 s over two jobs (5218 s in the linear solves, 11 to 147
FGMRES iterations each, no Ritz value below zero).  In the last stage nine whole Newton
steps in a row were refused and halved (the residual down by a quarter a step) before the
quadratic convergence came; the line search now tries the least of the parabola through the
residual at 0, 1/2 and 1 as well, and says what it found.  The same mesh refined once (5 km
grid, 116 million unknowns) went through its forward solve, a gradient and a Hessian action
on 64 ranks.  hypre built with OpenMP (the same 2.32.0 with 64-bit global indices, before
PyMFEM's own on the library path, a rank's 8 cores) solves the collapsed problem 3.1 times
faster with the same Krylov counts (5 km, 2 ranks).

**NumPy's huge pages on many nodes** (`NUMPY_MADVISE_HUGEPAGE=0`).  The 1 km step (2.88
billion unknowns, 64 ranks on 8 nodes) spent 730 to 1060 s a linearization point setting up
its preconditioner, 440 to 1010 s of it in the collapsed problem's assembly on the host,
which takes 5 to 20 s elsewhere; the ranks' main threads were nearly all in the kernel.
NumPy asks for transparent huge pages on its large arrays (`madvise`), and on these nodes
(`defrag=madvise`) the kernel then compacts memory at every such page fault once free memory
is fragmented: 677 compaction stalls and 220 000 page migrations on a node in 10 s, and no
huge page got.  A conversion of 40 million entries from COO to CSR took 29.5 s there, and
2.0 s with `NUMPY_MADVISE_HUGEPAGE=0`.  With it the set-up takes 67 s, 19 s of it the
collapsed problem.  `ColumnStokes` prints the seconds of every step of that assembly, and of
the frame of the bed, on the slowest and the fastest rank.

**The shelves' stiffness taken onto a finer mesh** (`--friction-from`).  At 2 km the forward
solve above had ice at 33 km/a on 1800 km^2 of floating ice by the Siple Coast's grounding
line, beside a shelf at 1 km/a.  The inversion (`real_a10f`, and `real_a10g` with its prior
of 0.7) had put the shelves' log stiffness at -4 to -5 on a few nodes there, where 98 % of its
shelf nodes lie between -1.7 and 1.6: its 10 km cells hemmed in a pocket of floating ice,
and only ice a million times softer let it move as observed.  On 2 km cells the pocket is
open.  `parameter_from_run` keeps the stiffness it takes from a run within that run's 1 and
99 %: the tails compensate for the run's own grid (at 20 km the discharge moves from 1436 to
1453 Gt/a).

**A realistic inversion** (`--noise-floor`, `--prior matern`).  Two settings of the paper's
observed problem do not carry over to the shelves and fine margins.  Its noise, 10 % of
the speed plus an epsilon, is 0.003 m/a at a node that does not move, so the nearly
stagnant nodes carry most of the misfit: on the adapted mesh the inversion slowed the whole
sheet to fit them.  `--noise-floor 5` adds 5 m/a in quadrature, the size of the velocity
maps' own errors.  Its prior, `(-gamma Laplacian + delta)^-2` at gamma 10 and delta 1e-5,
has a pointwise std of about 25 in beta, and where the data say little the Laplace
posterior is that prior.  At 40 km the MAP point has a frozen bed near Ross Island (beta
at its cap, where the speed no longer depends on it); a posterior sample put beta at -50
there and the ice at 2.4 million m/a, and the samples of the predictions were bimodal.
`--prior matern` is a Matern prior of `--prior-std` and `--prior-corr` (2 and 150 km here)
centred on the mean friction of the driving stress, with theta 0 on the shelves.
`--prior-std-shelf` gives the shelves' log stiffness a std of its own: the prior's operator
is multiplied by `--prior-std / --prior-std-shelf` at the shelves' nodes, which leaves the
correlation length as it is and moves the std from one value to the other within about
that length of the grounding line.  A shelf's speed goes as `exp(-3 theta)`, so a std of 2
lets it change by a factor of 400.
Gauss-Newton starts from the friction of the driving stress fitted six times to the
observed speed (`--init fit:6`); started from the 40 km MAP point of the paper's prior, the
cost was the new prior's term.

**From an inversion to a finer mesh** (`scale.py --friction-from`).  The parameter of the
MAP point is interpolated linearly between the run's nodes (the nearest of them outside).
A joint inversion's parameter is the friction at the nodes that touch a grounded cell of
its grid and the log stiffness at the others.  Each is taken from its own nodes onto the
new mesh's nodes of the same kind, because the grounding line lies elsewhere on a finer
grid.  One field interpolated across both blends them there: from the 10 km run onto 5 km
cells, 7082 nodes came out more than 0.5 off in the log, by up to 5.9: 5695 of them shelf
nodes given part of the friction, 1387 grounded ones given part of the stiffness.

**What was checked.**  The gradient and the linearized state against finite differences
(first order in the step) and the symmetry of the Gauss-Newton Hessian, with the shelves
(40 km: 1.7e-3 and 1.5e-4 at a step of 1e-4, symmetric to 4e-14), on the adapted mesh
(8.7e-4 and 1.0e-4, 1.4e-14) and with the shelves' stiffness (1.2e-3 and 1.1e-4, 7e-12);
the assembled Jacobian against a finite difference of the residual on a uniform and an
adapted mesh (2.9e-7 and 2.3e-7 at 1e-4, falling with the step); the two solvers on the
same problem with shelves (the same discharge to the last digit printed).

**Three inversions of the observed velocities with the shelves** (the commands above;
`real20` is `real_a10f`'s setting on a uniform 20 km mesh, the friction alone):

| | real40 | real20 | real_a10f |
|---|---|---|---|
| mesh | 40 km, 3 layers | 20 km, 1 layer | adapted, 10 to 80 km, 1 layer |
| parameter | friction, 8006 | friction, 31 396 | friction 26 154, shelves' stiffness 13 460 |
| prior; noise | the paper's | Matern, std 2, 150 km; floor 5 m/a | the same |
| MAP point | 15 GN, 598 CG | 17 GN, 349 CG | 19 GN, 587 CG |
| shelves: modelled / observed speed, median (area-weighted) | 2.30 (2.56) | 1.63 (1.86) | 0.98 (0.95) |
| grounded ice, the same | 0.93 (0.60) | 1.00 (0.74) | 0.79 (0.69) |
| discharge of the grounded ice at the MAP point | 2379 Gt/a | 1672 Gt/a | 1160 Gt/a |
| calving at the MAP point | 3481 Gt/a | 2998 Gt/a | 1514 Gt/a |
| posterior's misfit Hessian | sparse, 36 products | sparse, 144 products | low rank, 4550 eigenpairs |

The discharge observed is about 2000 Gt/a and the calving 1089 +- 139 Gt/a (Rignot et al.
2013).  Inverting the shelves' stiffness brings their speed to the observed one and the
calving at the MAP point from 2998 to 1514 Gt/a, 430 Gt/a above the observed where it was
1900; where the shelves keep their temperature's stiffness they run 1.6 to 2.6 times too
fast.  The grounded ice is too slow where it is fast, narrow outlets in
10 km cells, and its discharge is low.  At the fronts of Thwaites' and Pine Island's shelves
13 nodes run faster than any observation (to 11.9 km/a against 4.5).

**Point spread functions where they are local.**  On `real20` the sparse Hessian from 144
products (combs 240 km apart, entries within 120 km, 103 a row) gives the Hessian's own
products to 0.5 % on white vectors and on prior samples, and the posterior's std of beta
falls from 2.01 to 1.21 (the rms over the nodes).  The columns are stretched along the flow
(median aspect 1.48, the long axis 5 degrees from the flow) and 2.4 times as wide under more
than 3 km of ice as under less than 1 km.  On `real_a10f` the same construction at a 100 km
reach is 49.6 % off on white vectors and 87.9 % on prior samples, and the matrix with the
prior has 214 negative eigenvalues: 20.9 % of the combs' response lies more than 100 km from
every tooth, 19.9 % of it on the shelves' nodes and 0.9 % on the grounded ones.  A shelf is a
membrane, and its stiffness at one node moves the whole shelf.  That run's posterior is the
low rank's (2114 eigenvalues above 1).

**Point spread functions against the low rank at 5 km** (`hessian_compare.py`, its record in
`out/real_a5n_psf/compare*/compare.json`).  The 5 km inversion with one normal per node has
141 233 parameters, 54 533 of them on the shelves, and a Hessian whose eigenvalues against the
prior reach 6747, 16 967 of them above 1 (the low rank of its Laplace approximation: 17 570
columns, 35 140 products).  Combs 240 km apart (2304 products) give every node's column within
120 km; 17.5 % of their response lies beyond 120 km of every tooth, 15.5 % on the shelves.  In
the quadratic form of prior samples, `|v^T (H~ - H) v| / v^T H v`:

| approximation | products | error | least eigenvalue against R | CG iterations on (H + R) w = b to 1e-8 |
|---|---|---|---|---|
| the prior alone | 0 | | | 541 |
| low rank, 1070 / 4070 / 8070 columns | 2140 / 8140 / 16 140 | 0.55 / 0.25 / 0.13 | | 391 / 190 / 102 |
| PSF (`psf_from_combs`), sample points 20 km apart | 144 | 0.080 | -690 | over 300 with 1037 R |
| every column within 120 km | 2304 | 0.086 | -608 | 292 with 913 R |
| the same, tapered (`taper=True`) | 2304 | 0.027 | -11.5 | 213 with 18.3 R |
| tapered, grounded ice alone | 2304 | 0.41 | +0.0045 | over 300 |

The PSF reads the quadratic form a hundred times cheaper than the low rank, but no sparse
approximation is positive against the prior (`H~ + R` needs its eigenvalues above -1): the
data outweigh the prior up to 6747 times, so errors of a few per cent are tens of the
prior's precision, a cut-off is no positive definite kernel, and on the shelves the combs read
each other's tails.  Wendland's taper (the Schur product of ensemble Kalman filters) makes
exact columns positive on grounded ice; clipping negative eigenpairs (1821 below -1 with the
shelves), low ranks of what a sparse matrix leaves and grounded ice alone did not give a
positive approximation that preconditions better than the low rank.  Shifted by a multiple of
the prior, the tapered matrix is the best preconditioner per product (213 iterations from 2304
products; the low rank needs 4000 to 8000), but no posterior.  A PSF posterior here needs an
operator positive by construction (the square roots of symbols, as in
`applications/marmousi/psf.py`) and the shelves taken apart.

**The predictions and their uncertainty** (Gt/a): at the MAP point with the linearized
posterior std `sqrt(g^T Gamma_post g)`, then the mean (std) of posterior samples pushed
through the nonlinear problem.  `real_a10g` is `real_a10f` with `--prior-std-shelf 0.7`,
from its MAP point (14 GN, 480 CG; 1864 eigenvalues above 1):

| | real20 | real_a10f (the shelves' std 2) | real_a10g (the shelves' std 0.7) |
|---|---|---|---|
| discharge of the grounded ice | 1672 +- 43; 1831 (39) | 1160 +- 33; 1351 (72), 4 samples | 1122 +- 30; 1261 (49) |
| across the grounding line | 1031 +- 11; 1072 (10) | 674 +- 21; 705 (9) | 640 +- 18; 659 (19) |
| calving | 2998 +- 7; 3029 (7.5) | 1514 +- 119; 3998 to 10 797 | 1523 +- 90; 1855 (181) |
| Totten Glacier's discharge | 61.5 +- 2.1; 64.2 (3.5) | 40.7 +- 5.1; 41.4 (3.3) | 37.1 +- 4.6; 37.4 (3.7) |

The friction alone gives tight predictions of a model whose shelves run 1.6 times too fast:
its calving is three times the observed, with a std of 7 Gt/a.  With the shelves' stiffness
inverted the calving at the MAP point is near the observed, and uncertain.  Under the
friction's prior (std 2 on theta) the samples' calving is 2.6 to 7 times the MAP point's,
which the linearized std (119 Gt/a) does not see, and 4 of the 16 samples ended: two forward
solves did not converge in 40 Newton steps (after nearly two hours each, the parameter
walked from the MAP point in pieces), two were unfinished when four jobs' two hours ran out,
and eight were not begun.  A shelf's speed goes as `exp(-3 theta)`, and the stiffness at the
fronts keeps a std of 0.98 after the data (1.72 before).  With a std of 0.7 on the shelves'
stiffness the MAP point hardly moves (calving 1523 Gt/a, the shelves at 0.97 of the observed
speed), every sample solves in 3 to 4 minutes, and the calving is 1855 +- 181 Gt/a over 16
samples, above the MAP point by more than three times its linearized std.  In every run the
samples' discharge is above the MAP point's, by 1 to 16 %: the sliding speed goes as
`exp(-beta)`, and the mean of an exponential exceeds the exponential of the mean.
