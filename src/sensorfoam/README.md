# SensorFOAM methods and Python API

## Start with two cells

Suppose two cells have temperatures 300 and 330 K and volumes 1 and 2 m³.
A point sensor at cell 0 reads 300 K. A probe covering both cells reads
`(300 × 1 + 330 × 2) / 3 = 320 K`. The larger cell contributes more.
To check an interpolant, apply the same probe to the predicted field.
The two individual predictions can differ from the true temperatures
even when their weighted mean is exactly 320 K.

Try [the sensor lesson](../../examples/09_sensors.ipynb) on a moving warm
spot. Before running it, predict which probe will register the highest peak.

## From cases to a state matrix

A snapshot contains all selected fields at one case and time. Let $X$ be the
state matrix with $N$ rows and $n$ snapshots. A column is one state. A field
occupies the half-open row interval `[start, stop)` in `field_layout`.
The weight $w_i$ is the volume of the cell represented by row $i$.

| Call | Result and convention |
|---|---|
| `SnapshotManager(path, include_zero=False)` | Discover cases in name order and times in numeric order. IDs have the form `case/time`. |
| `manager.create_split(training_snapshot_ids=ids)` | Return training and test lists in catalog order. For sampling, use `case_fraction`, `time_fraction_per_case` and `random_seed`. |
| `SnapshotMatrixBuilder(fields, storage="auto")` | Configure fields in row order. Each dictionary specifies `path` and optionally `vector_mode`. |
| `builder.build(snapshots, name)` | Return a dictionary with storage, shape, IDs, layout, mesh, weights, masks and either `matrix` or `hdf5_path`. |
| `read_snapshot_matrix(result, rows=..., columns=...)` | Read integers or slices from either backend. With no slices this loads all values. |
| `builder.mask_mesh_zones(result, region_masks)` | Update eligible cells per region in place. Use `None` for the default region. |
| `builder.mask_fields(result, field_masks)` | Update eligible cells for individual fields. The intersection of both masks determines eligible centers. |

A vector stored as components occupies three consecutive blocks in x, y, z
order, each with its own copy of the cell volumes. A stored magnitude uses
one block. Training and test cases must share cell ordering, mesh geometry,
field order and units. Matching array shapes alone cannot establish this.
Use a split by case when evaluating a previously unseen operating condition.

## Measurements

Construct `Sensor(result, field, definition)` with a builder result. Call
`sensor.measure(matrix, cells, column=None)` with the full state vector,
matrix or an open HDF5 dataset. Cell indices are local to that field.
One cell on a matrix gives one reading per column. Several cells give an
array of shape (centers, columns). Supplying a column removes the column axis.

Let $d_{ij}$ be the distance from cell center $i$ to center $j$. A spatial
sensor computes

$$
L_i(u)=\frac{\sum_j w_j k(d_{ij}) u_j}{\sum_j w_j k(d_{ij})}.
$$

| Type | Rule |
|---|---|
| `point` | Read $u_i$. Default for scalars and stored speed. |
| `volume_average` | Use $k(d)=1$ for $d<R$ and zero elsewhere. Supply a positive `radius` $R$. |
| `gaussian` | Use $k(d)=\exp(-d^2/(2s^2))$ with positive `sigma` $s$. |
| `vector_magnitude` | Read stored speed, or compute the Euclidean length of three components at a cell. Default for raw components. |

Lengths use mesh units. Placement masks limit centers. Cells outside a mask
can contribute to an average. A constant scalar field is unchanged by either
normalized averaging rule.

**Linearity matters.** Opposite vectors each have positive speed but their
sum has zero speed. Taking a magnitude after combining vectors is nonlinear.
For linear interpolation of speed, use `vector_mode="magnitude"` when building
the matrix. A sensor then samples a scalar row, including signed residuals.
DGEIM requires this representation for velocity observations. GEIM retains
raw-component readings with a warning. Its interpolation guarantee and linear
noise interpretation need linear observations.

## Weighted proper orthogonal decomposition (POD)

Use `PODCalculator(number_of_modes=r, center=False, scale_fields=False)` and
call `fit(train)`. Let $Y$ be the preprocessed training matrix. Centering
subtracts each row's training mean. Scaling divides each field by its largest
training-column norm after centering. A negligible scale is rejected.
With $W=\mathrm{diag}(w)$, take the thin singular value decomposition

$$
W^{1/2}Y=U\Sigma V^T,\qquad \Phi=W^{-1/2}U_{:,1:r}.
$$

Then $\Phi^T W\Phi=I$ because the columns of $U$ are orthonormal.
The result contains `pod_modes`, all `singular_values`, `mean_snapshot`,
`field_scales`, `number_of_modes` and `training_shape`. Check retained energy
with the sum of the first $r$ squared singular values divided by the sum of
all squared singular values. A zero matrix has no defined energy fraction.
The SVD is dense even for HDF5 input. The `linf` option changes field scaling
and selection scores. POD orthogonality always uses volume weights.

## GEIM and DGEIM

Both methods accept `rank`, ordered `observable_fields` and an optional
`sensor_definitions` dictionary keyed by field path. A field can be
reconstructed without being observable. The default field norm is
$\sqrt{\sum_i w_i u_i^2}$. With `apply_active_mask_to_norm=False`, all
cells participate in scoring while locations remain restricted.

### GEIM learns the basis and sensors together

1. Start with residual matrix $X$. Choose the field and snapshot with
   the largest field norm. Later steps compare the field's residual norm
   with its own original norm by taking their ratio.
2. The chosen residual column becomes basis vector $q_j$. Select the
   eligible center with largest absolute reading. Save the signed scale
   $s_j=L_j(q_j)$ and subtract $q_j L_j(e)/s_j$ from each residual $e$.
3. For linear readings, applying $L_j$ to the updated residual gives zero.
   Earlier readings remain zero by induction. Thus $A_{ij}=L_i(q_j)/s_i$
   is lower triangular with unit diagonal in exact arithmetic.
4. For a new state $x$, solve $Ac=y$ with $y_i=L_i(x)/s_i$. The prediction
   $Qc$ matches each selected linear measurement when the solve is exact.

`GEIMTrainer(...).fit(train, model_path, candidate_indices_by_field=None)`
returns the selected fields, local indices, coordinates, snapshot IDs, sensor
types, scales, interpolation matrix and model path. Optional `dead_radius`
excludes nearby candidate centers after each selection. HDF5 stores the
basis and model metadata. The residual workspace is temporary.

`GEIMReconstructor(path).measure(test, rank)` returns **normalized** readings
with shape (rank, snapshots). `reconstruct(test, rank, storage="same")`
returns a matrix result for `read_snapshot_matrix`. For disk output give
a separate `output_path`. Both calls use the first `rank` trained sensors.

### DGEIM selects sensors on POD modes

`DGEIM(rank, observable_fields, ...)` centers and scales by default. For each
mode, subtract its interpolant from earlier modes, compare the relative
field residuals and select an unused center. Now $A_{ij}=L_i(\phi_j)$.
Averaging a mode usually differs from reading its value at the center.

`fit(train)` returns POD modes, singular values, sensor locations and
the interpolation system. `sensor_global_rows` locates centers in the full
state. `reconstruct(test, rank=None)` uses the training mean and scales,
solves for the coefficients and returns `processed_matrix`, `coefficients`,
`rank` and the physical `matrix` after reversing the preprocessing.
Both methods currently sample held-out states supplied as builder results.

### Check stability independently

Both fit summaries contain `condition_numbers`. Entry `r - 1` is the
largest singular value divided by the smallest for the leading rank-$r$
interpolation system. A unit diagonal alone gives no bound on that ratio.
For example, a diagonal matrix with entries 1 and $10^{-10}$ turns a change
of $10^{-10}$ in the second reading into a unit change in its coefficient.

For floating-point precision $\epsilon$, the code warns above
$1/\sqrt{\epsilon}$ and rejects singular values at or below
$r\epsilon$ times the largest. The warning is a sensitivity heuristic.
Compare held-out errors and noise amplification before choosing a rank.
DGEIM also excludes modes below the numerical rank of the training data.
The error analysis module computes the best weighted fit with a chunked QR
reduction and a column-scaled least-squares solve. At a fixed rank its
global weighted projection error should be no larger than the interpolation
error, up to rounding.

## Error analysis

Suppose a two-cell field has reference values 3 and 4, both cell volumes
are one, and the prediction is 0 and 4. The error norm is 3. The reference
norm is 5, so the relative error is 0.6. The analyzer repeats this calculation
for each snapshot before summarizing the distribution.

[Lesson 4](../../examples/04_geim.ipynb) compares the error of sensor-based
reconstruction with the best weighted fit in the same span. Starting with
a fitted GEIM model and a test result, use

```python
from sensorfoam.analysis import GEIMErrorAnalysis

analysis = GEIMErrorAnalysis(test, model.model_path)
ranks = [1, 2, 4]
predictions = {r: model.reconstruct(test, rank=r, storage="memory") for r in ranks}
errors = analysis.analyze_reconstructions(predictions)
projections = analysis.analyze_projections(ranks)

print(errors[4]["fields"]["T"]["relative_stats"]["q95"])
print(projections[4]["global"]["relative_stats"]["mean"])
```

For one rank use `reconstruction_errors(prediction)` or
`projection_errors(rank)`. Each returns `fields` keyed by field path and
a `global` report. Each report includes `absolute` and `relative` arrays in
snapshot order. The `absolute_stats` and `relative_stats` dictionaries
contain mean, median, maximum and requested quantiles (q05, q50 and q95 by
default). Relative errors with reference norm at or below `zero_tolerance`
are NaN and excluded from summaries. If no values remain, the statistics
are NaN. The reference data must remain unchanged during analysis.

The default field norm is volume-weighted L2. With `norm="linf"`, each
field uses the largest absolute entry. In both cases the global norm is
the square root of the sum of squared field norms. Global relative error
divides the global error norm by the global reference norm. The default
report includes every cell. With `use_active_masks=True` the reporting
domain uses the reference region and field mask intersection, repeated for
each vector component. Use identical reporting domains to compare placements.

Projection minimizes the volume-weighted squared error across the entire
reporting domain. The lower bound applies to the global weighted L2 error,
not necessarily to individual fields or maximum errors. The projection's
`condition_number` describes the column-scaled weighted basis. The fitted
model's `condition_numbers` describe its interpolation systems.

### Other linear bases

`BasisErrorAnalysis(test, basis)` accepts a dense matrix with one basis
vector per column. The rows must already match the physical state units
and ordering. For example, use `fit["pod_modes"]` from a POD or DGEIM fit
with `center=False` and `scale_fields=False`. Centered modes alone omit
the training mean. Scaled modes also require conversion back to physical
units. To evaluate a DGEIM reconstruction use its physical result directly
with `reconstruction_errors`.

Both classes inherit from `ErrorAnalysis`. To support a different basis
store, implement `_open_basis()` as a context manager yielding a matrix
that supports row and column slicing. The base class reads up to
`row_chunk_size` rows at once and shares all scoring and projection logic.

## Noise and plots

`NoiseSensitivityAnalyzer(model, ranks=[...], noise_cases=[(mean, sigma)],
n_realizations=..., seed=...).run(test)` uses independent Gaussian errors
across normalized GEIM readings. Each rank and noise case reuses the same
draws across snapshots. Spatial Gaussian width and measurement noise
standard deviation describe different quantities.

Write $H=QA^{-1}$ for the response to normalized readings and $P=H^T W H$.
For independent errors with common mean $\mu$ and standard deviation
$\sigma$, expanding the squared weighted norm and taking expectations gives

$$
E\|H\eta\|_W^2 = \sigma^2\mathrm{tr}(P)+\mu^2\mathbf{1}^T P\mathbf{1}.
$$

The output includes `trace_by_field`, `global_trace`, `global_lambda`
(the largest weighted amplification), and theoretical root mean square
errors. These describe the weighted norm even when empirical field errors
use `linf`. Global empirical errors combine field norms in quadrature.
Global norms over mixed physical units depend on the units chosen.

`field_samples(comparison=..., rank=..., snapshot=..., field_path=...)`
returns one row per noise case and one column per realization.
Use `"true"` to include clean reconstruction error or `"reconstruction"`
to isolate the noise contribution. With `normalized=True` the denominator
is the true field norm. `global_samples` combines fields.

Import plotters from `sensorfoam.visualization`. Use
`MeshVisualizer2D.plot_geometry_mask` for masks, `PODModePlotter.fit`
and `plot_modes` for POD, `GEIMDGEIMVisualizer2D` for `plot_basis`,
`plot_reconstruction` and `plot_sensor_locations`, and
`NoiseSensitivityPlotter.plot_snapshot` for the noise experiment.
See [the lessons](../../examples/README.md) and [independent numerical checks](../../tests/test_numerics.py).
