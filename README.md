# NDCSO

MATLAB implementation of the **Adaptive Diatom Contact-Switching Optimizer** for bounded, single-objective minimization. The optimizer and its contact model are both in `NDCSO.m`.

Package contact — Dr. Ahmad Al Hwaitat (a.hwaitat@ju.edu.jo).

## Run a benchmark

Open the directory containing `NDCSO.m` as the MATLAB **Current Folder**. Run either command.

| MATLAB command | Default problem | How to select another problem |
| --- | --- | --- |
| `Main_NDCSO_CEC_2022_Functions` | CEC2022 F1, 10 variables | Set `functionID` to 1–12. All 12 functions support `dim = 10` and `dim = 20`. |
| `Main_NDCSO_Classical_23_Functions` | Classical F1 (sphere), 30 variables | Set `functionName` to `'F1'` through `'F23'`. `NDCSO_Get_F.m` supplies the bounds and dimension. |

Each example runs one problem with 50 individuals and a budget of 25,000 objective evaluations (50 × 500). The script leaves `bestScore`, `bestPosition`, `convergenceCurve`, and `info` in the MATLAB workspace.

## Use your own objective

Pass a function that accepts a row vector and returns a scalar. Bounds can be scalars or vectors with one entry per variable.

```matlab
fobj = @(x) sum(x.^2);
opts = struct('Seed', 1, 'MaxFEs', 25000);
[bestF, bestX, curve, info] = NDCSO(50, 500, -100, 100, 10, fobj, opts);
plot(info.CheckpointFEs, curve);
xlabel('Objective evaluations');
ylabel('Best objective so far');
```

The optional seventh argument sets the seed, evaluation budget, or other options documented in `NDCSO.m`. The default budget is the population size multiplied by the iteration argument.

## Benchmark files

The CEC2022 example calls the bundled `cec22_test_func.mexw64` for 64-bit Windows MATLAB. The corresponding C++ source is `cec22_test_func.cpp`. Keep the `input_data` directory beside the example script. The classical example uses the bundled third-party benchmark functions in `NDCSO_Get_F.m` and runs entirely in MATLAB.
